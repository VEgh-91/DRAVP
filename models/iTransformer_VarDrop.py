"""
models/iTransformer_VarDrop.py
──────────────────────────────────────────────────────────────────────────────
iTransformer + VarDrop drop-in model for Time-Series-Library.

Register in TSLib by adding to exp/exp_main.py (or exp/exp_long_term_forecasting.py):

    from models.iTransformer_VarDrop import Model as iTransformer_VarDrop
    ...
    model_dict = {
        ...
        'iTransformer_VarDrop': iTransformer_VarDrop,
    }

Then run with --model iTransformer_VarDrop.

VarDrop hyper-parameters exposed as CLI args:
    --vardrop_k   (int, default 3)   dominant frequencies for k-DFH hash
    --vardrop_gs  (int, default 1)   max variates retained per group (group size)
"""

import torch
import torch.nn as nn

# TSLib internal imports (relative)
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted

# VarDrop module (place VarDrop_kDFH.py inside TSLib's layers/ folder)
from layers.VarDrop_kDFH import kDFH


class Model(nn.Module):
    """
    iTransformer backbone with VarDrop variate-token pruning.

    Identical to the standard iTransformer except that during *training*,
    k-DFH is applied to x_enc to select a subset of variate tokens before
    embedding.  At *inference* all variates are forwarded normally.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)
        self.use_norm = getattr(configs, 'use_norm', True)

        # VarDrop hyper-parameters (with safe defaults)
        self.vardrop_k  = getattr(configs, 'vardrop_k',  3)
        self.vardrop_gs = getattr(configs, 'vardrop_gs', 1)

        # k-DFH module (stateless — no learned params)
        self.kdfh = kDFH(k=self.vardrop_k, gs=self.vardrop_gs)

        # ── Embedding ──────────────────────────────────────────────────────
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model,
            configs.embed, configs.freq, configs.dropout
        )

        # ── Encoder ───────────────────────────────────────────────────────
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False, configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=self.output_attention
                        ),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        # ── Projector ─────────────────────────────────────────────────────
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    # ──────────────────────────────────────────────────────────────────────
    def forecast(self, x_enc, x_mark_enc):
        B, T, N = x_enc.shape

        # ── Instance normalization (全量 N 个 variate 做，保存统计量用于还原) ──
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()   # (B, 1, N)
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            ).detach()                                       # (B, 1, N)
            x_enc = x_enc / stdev

        # ── VarDrop pruning (training only) ───────────────────────────────
        if self.training:
            selected_idx = self.kdfh(x_enc)                # (S,)
            if selected_idx.shape[0] == N:
                selected_idx = None                        # 没有实际剪枝
        else:
            selected_idx = None                            # 推理时全量

        if selected_idx is not None:
            x_in = x_enc[:, :, selected_idx]              # (B, T, S) — 仅用于 kDFH，不再传给 embedding
        else:
            x_in = x_enc

        # ── Embedding → Encoder → Projector ──────────────────────────────
        # DataEmbedding_inverted 在 x_mark_enc 不为 None 时会把时间特征也拼成 token
        # 导致输出 token 数变成 N + mark_dim，与 iTransformer 原始做法一致，传 None
        enc_out = self.enc_embedding(x_enc, None)          # (B, N, d_model)

        # 剪枝：只取 selected_idx 对应的 token 进 encoder
        if selected_idx is not None:
            enc_out = enc_out[:, selected_idx, :]          # (B, S, d_model)

        enc_out, _ = self.encoder(enc_out, attn_mask=None) # (B, S_or_N, d_model)
        dec_out = self.projector(enc_out).permute(0, 2, 1) # (B, pred_len, S_or_N)

        # ── 还原被剪枝的 variate ──────────────────────────────────────────
        if selected_idx is not None:
            S = selected_idx.shape[0]
            full_out = torch.zeros(B, self.pred_len, N,
                                   dtype=dec_out.dtype, device=dec_out.device)
            full_out[:, :, selected_idx] = dec_out         # (B, pred_len, S) → 正确写入

            # 被剪掉的 variate 用保留 variate 预测均值填充
            dropped_mask = torch.ones(N, dtype=torch.bool, device=x_enc.device)
            dropped_mask[selected_idx] = False
            if dropped_mask.any():
                mean_pred = dec_out.mean(dim=2, keepdim=True)  # (B, pred_len, 1)
                full_out[:, :, dropped_mask] = mean_pred.expand(
                    B, self.pred_len, int(dropped_mask.sum())
                )
            dec_out = full_out                             # (B, pred_len, N)

        # ── 逆归一化（用全量 N 的统计量）────────────────────────────────
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1)

        return dec_out  # (B, pred_len, N)

    # ──────────────────────────────────────────────────────────────────────
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc)
        return dec_out[:, -self.pred_len:, :]   # (B, pred_len, N)