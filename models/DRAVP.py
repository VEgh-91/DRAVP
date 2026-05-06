"""
DRAVP: Dynamic Redundancy-Aware Variate Pruning
for Efficient Long-Term Multivariate Time Series Forecasting

架构：
  模块A — DRSM: 动态冗余评分（Pearson互信息，滑动窗口）
  模块B — AVPM: 自适应变量剪枝（软门控 top-K）
  Backbone — iTransformer（不修改原始结构）
  模块C — PRM: 预测还原（加权插值还原被剪枝变量）

接口完全兼容 TSlib，放入 models/ 目录即可。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class DRSM(nn.Module):
    """
    Dynamic Redundancy Scoring Module（模块A）

    对每个输入窗口计算变量对之间的 Pearson 相关系数矩阵，
    作为冗余得分。相关系数越高 → 两变量携带信息越重叠 → 冗余度越高。

    输入: x (B, T, N)
    输出: S (B, N, N)  S[b,i,j] ∈ [-1,1]，绝对值越大越冗余
    """

    def __init__(self, use_window=True, window_ratio=0.5):
        super().__init__()
        self.use_window = use_window
        self.window_ratio = window_ratio  # 用多少比例的时间步计算相关

    def forward(self, x):
        # x: (B, T, N)
        B, T, N = x.shape

        # 可选：只用最近一段窗口，降低计算量
        if self.use_window:
            w = max(1, int(T * self.window_ratio))
            x_w = x[:, -w:, :]   # (B, w, N)
        else:
            x_w = x               # (B, T, N)

        # 强制用 float32 计算相关系数，避免 float16 下 std 下溢为 0 导致 NaN
        x_w = x_w.float()

        # 沿时间维度标准化，计算 Pearson 相关
        mean = x_w.mean(dim=1, keepdim=True)            # (B, 1, N)
        std  = x_w.std(dim=1, keepdim=True).clamp(min=1e-6)  # 用clamp而不是+eps，更安全
        x_norm = (x_w - mean) / std                     # (B, w, N)

        # S[b,i,j] = corr(var_i, var_j)
        S = torch.bmm(x_norm.transpose(1, 2), x_norm) / x_w.shape[1]
        # S: (B, N, N)，值域[-1, 1]

        # clamp防止浮点误差导致值域溢出
        S = S.clamp(-1.0, 1.0).abs()

        # 对角线置零（自身不算冗余）
        mask = torch.eye(N, device=x.device).unsqueeze(0).bool()
        S = S.masked_fill(mask, 0.0)

        return S   # (B, N, N)，float32


class AVPM(nn.Module):
    """
    Adaptive Variate Pruning Module（模块B）

    根据 DRSM 输出的冗余矩阵 S，为每个变量计算保留权重，
    用软门控 top-K 选出信息量最大的 K 个变量。

    训练时：软权重缩放（可微）
    推理时：硬 top-K 选择（省计算）
    """

    def __init__(self, top_k_ratio=0.7):
        super().__init__()
        self.top_k_ratio = top_k_ratio
        # 可学习的温度参数，控制门控的"硬度"
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x_embed, S, training=True):
        """
        x_embed: (B, N, d_model)  — iTransformer 的变量 embedding
        S:       (B, N, N)        — 冗余得分矩阵
        返回:
          x_pruned:   (B, K, d_model)  — 保留的 K 个变量
          keep_idx:   (B, K)           — 保留的变量索引
          gate_score: (B, N)           — 每个变量的保留权重（用于PRM还原）
          K:          int
        """
        B, N, D = x_embed.shape
        K = max(1, int(N * self.top_k_ratio))

        # 每个变量与其他变量的最大冗余度
        # max_redundancy[b, i] = max_j S[b,i,j]
        max_redundancy, _ = S.max(dim=-1)   # (B, N)

        # 保留得分 = 1 - 冗余度（冗余越高越不值得保留）
        gate_score = 1.0 - max_redundancy   # (B, N)，值域[0,1]

        if training:
            # 训练时：软权重缩放，保持梯度流动
            soft_gate = torch.sigmoid(gate_score.float() / self.temperature.abs().clamp(min=1e-4))
            soft_gate = soft_gate.unsqueeze(-1)          # (B, N, 1)
            x_gated   = x_embed * soft_gate              # (B, N, d_model)

            # 仍然选 top-K，但用 soft 权重加权的 embedding
            _, keep_idx = gate_score.topk(K, dim=-1)    # (B, K)
            keep_idx_exp = keep_idx.unsqueeze(-1).expand(-1, -1, D)
            x_pruned = torch.gather(x_gated, 1, keep_idx_exp)  # (B, K, d_model)

        else:
            # 推理时：硬 top-K，真正减少 token 数量
            _, keep_idx = gate_score.topk(K, dim=-1)    # (B, K)
            keep_idx_exp = keep_idx.unsqueeze(-1).expand(-1, -1, D)
            x_pruned = torch.gather(x_embed, 1, keep_idx_exp)  # (B, K, d_model)

        return x_pruned, keep_idx, gate_score, K


class PRM(nn.Module):
    """
    Prediction Restoration Module（模块C）

    被剪枝的变量没有经过 backbone，用保留变量的预测结果
    按冗余权重加权插值来还原其预测值。

    无额外可学习参数，纯插值，轻量且可解释。
    """

    def forward(self, pred_kept, keep_idx, S, N, pred_len):
        """
        pred_kept: (B, K, pred_len)  — 保留变量的预测
        keep_idx:  (B, K)            — 保留变量的索引
        S:         (B, N, N)         — 冗余矩阵（与pred_kept同dtype）
        N:         int               — 总变量数
        pred_len:  int

        返回: pred_full (B, N, pred_len) — 全变量预测
        """
        B, K, H = pred_kept.shape
        device   = pred_kept.device
        dtype    = pred_kept.dtype

        # ── 向量化实现，避免Python循环在高维数据集上极慢 ──────
        # W[b, i, k] = S[b, i, keep_idx[b, k]]，即变量i对保留变量k的冗余权重
        # keep_idx: (B, K) -> expand为 (B, N, K) 用于gather
        idx_exp = keep_idx.unsqueeze(1).expand(B, N, K)     # (B, N, K)
        W = torch.gather(S, dim=2, index=idx_exp)            # (B, N, K)

        # 归一化权重，零行退化为均匀权重
        W_sum = W.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, N, 1)
        W = W / W_sum                                         # (B, N, K)

        # 用权重对保留变量的预测加权求和，得到全变量插值预测
        # pred_kept: (B, K, H) -> (B, 1, K, H) broadcast
        # W:         (B, N, K) -> (B, N, K, 1)
        pred_interp = torch.einsum('bnk,bkh->bnh', W, pred_kept.to(dtype))  # (B, N, H)

        # 已保留的变量直接用自己的预测覆盖插值结果（更精确）
        pred_full = pred_interp.clone()
        # scatter保留变量的真实预测
        idx_kept_exp = keep_idx.unsqueeze(-1).expand(B, K, H)   # (B, K, H)
        pred_full.scatter_(1, idx_kept_exp, pred_kept.to(dtype))

        return pred_full   # (B, N, pred_len)


# ─────────────────────────────────────────────────────────────
#  主模型
# ─────────────────────────────────────────────────────────────

class Model(nn.Module):
    """
    DRAVP 主模型

    TSlib 标准接口：
      __init__(configs)
      forward(x_enc, x_mark_enc, x_dec, x_mark_dec) -> (B, pred_len, N)
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len  = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)

        # 消融控制开关（通过 configs 传入）
        self.disable_drsm = getattr(configs, 'disable_drsm', False)
        self.disable_prm  = getattr(configs, 'disable_prm',  False)
        top_k_ratio       = getattr(configs, 'top_k_ratio',  0.7)

        # ── 模块A: DRSM ──────────────────────────────────────
        self.drsm = DRSM(use_window=True, window_ratio=0.5)

        # ── 模块B: AVPM ──────────────────────────────────────
        self.avpm = AVPM(top_k_ratio=top_k_ratio)

        # ── iTransformer Backbone ────────────────────────────
        # 完全复用 iTransformer 的组件，不修改任何层
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout
        )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=self.output_attention
                        ),
                        configs.d_model,
                        configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        # 投影头：d_model → pred_len（每个变量独立预测）
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # ── 模块C: PRM ───────────────────────────────────────
        self.prm = PRM()

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """
        x_enc:      (B, seq_len, N)
        x_mark_enc: (B, seq_len, time_features)
        返回:       (B, pred_len, N)
        """
        B, T, N = x_enc.shape

        # ── 实例归一化（RevIN 风格，float32 防止 sqrt 下溢）────
        # 强制 float32 计算均值和标准差，完成后转回原始 dtype
        orig_dtype = x_enc.dtype
        x_enc_f = x_enc.float()
        means = x_enc_f.mean(dim=1, keepdim=True).detach()
        x_enc_f = x_enc_f - means
        stdev = torch.sqrt(x_enc_f.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_enc_f = x_enc_f / stdev
        # 转回原始 dtype 供后续使用
        x_enc = x_enc_f.to(orig_dtype)
        means  = means.to(orig_dtype)
        stdev  = stdev.to(orig_dtype)

        # ── 模块A: 计算冗余得分矩阵（始终 float32，避免 fp16 精度问题）
        if self.disable_drsm:
            S = torch.rand(B, N, N, device=x_enc.device, dtype=torch.float32)
            eye = torch.eye(N, device=x_enc.device).unsqueeze(0).bool()
            S = S.masked_fill(eye, 0.0)
        else:
            S = self.drsm(x_enc)    # (B, N, N)，DRSM内部已强制float32

        # ── iTransformer Embedding ─────────────────────────────
        # enc_embedding 在不同TSlib版本可能返回1个或2个值，兼容两种情况
        _emb_out = self.enc_embedding(x_enc, x_mark_enc)
        x_embed_full = _emb_out[0] if isinstance(_emb_out, (tuple, list)) else _emb_out
        x_embed = x_embed_full[:, :N, :]   # (B, N, d_model)

        # ── 模块B: 变量剪枝（S转为x_embed的dtype，统一类型）─────
        S_cast = S.to(x_embed.dtype)       # 统一dtype，消除混合精度NaN
        x_pruned, keep_idx, gate_score, K = self.avpm(
            x_embed, S_cast, training=self.training
        )
        # x_pruned: (B, K, d_model)

        # ── Backbone: Encoder ──────────────────────────────────
        _enc_out = self.encoder(x_pruned, attn_mask=None)
        enc_out = _enc_out[0] if isinstance(_enc_out, (tuple, list)) else _enc_out
        # enc_out: (B, K, d_model)

        # ── 投影到预测长度 ──────────────────────────────────────
        pred_kept = self.projector(enc_out)    # (B, K, pred_len)

        # ── 模块C: 还原全变量预测 ──────────────────────────────
        if self.disable_prm or K == N:
            # 消融B 或 无剪枝：x_embed 已截断到 (B, N, d_model)，直接全量过 encoder
            _enc_full = self.encoder(x_embed, attn_mask=None)
            enc_full = _enc_full[0] if isinstance(_enc_full, (tuple, list)) else _enc_full
            pred_full_t = self.projector(enc_full)   # (B, N, pred_len)
        else:
            pred_full_t = self.prm(
                pred_kept, keep_idx, S_cast, N, self.pred_len
            )   # (B, N, pred_len)

        # ── 反归一化 ───────────────────────────────────────────
        pred_full_t = pred_full_t * stdev.squeeze(1).unsqueeze(-1)
        pred_full_t = pred_full_t + means.squeeze(1).unsqueeze(-1)
        # pred_full_t: (B, N, pred_len)

        # TSlib 期望输出格式: (B, pred_len, N)
        return pred_full_t.permute(0, 2, 1)