"""
预测曲线可视化脚本
对比 DRAVP vs iTransformer vs 真实值
用法: python plot_predictions.py
输出: prediction_curves.png（论文直接用）
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os

sys.path.insert(0, '.')

# ── 配置 ─────────────────────────────────────────────────────
DATASET_PATH = './dataset/ETT-small/ETTh1.csv'
SEQ_LEN  = 96
PRED_LEN = 96
PLOT_LEN = 96      # 图中显示多少步
VAR_IDX  = 0       # 画第几个变量（0=OT，目标变量）
N_VARS   = 7
DEVICE   = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# 颜色方案（论文风格）
COLOR_TRUE   = '#2C2C2A'   # 深灰，真实值
COLOR_DRAVP  = '#1D9E75'   # 绿色，DRAVP
COLOR_ITRANS = '#378ADD'   # 蓝色，iTransformer
COLOR_HIST   = '#F1EFE8'   # 浅灰，历史区域背景


# ── 数据加载 ─────────────────────────────────────────────────
def load_test_sample(n_sample=3):
    """从 HuggingFace 缓存读取 ETTh1 测试集样本"""
    from datasets import load_dataset
    from sklearn.preprocessing import StandardScaler

    ds = load_dataset('thuml/Time-Series-Library', 'ETTh1')
    # 合并所有 split 还原原始顺序
    import pandas as pd
    df = ds['train'].to_pandas()
    df = df.drop(columns=['date'], errors='ignore')
    data = df.values.astype(np.float32)

    # 和 TSlib 保持一致的 train/val/test 划分
    n = len(data)
    border1 = int(n * 0.7)
    border2 = int(n * 0.8)
    test_data = data[border2:]

    # 用训练集 fit scaler
    scaler = StandardScaler()
    scaler.fit(data[:border1])
    test_data = scaler.transform(test_data)

    samples = []
    indices = [100, 300, 500]
    for idx in indices:
        if idx + SEQ_LEN + PRED_LEN > len(test_data):
            break
        x    = test_data[idx : idx + SEQ_LEN]
        true = test_data[idx + SEQ_LEN : idx + SEQ_LEN + PRED_LEN]
        samples.append((x, true))

    return samples, scaler


# ── 模型推理 ─────────────────────────────────────────────────
def get_predictions(model_name, samples):
    # 尝试先找到 checkpoint，从文件夹名解析超参数
    ckpt_dir  = './checkpoints'
    ckpt_name = None
    ckpt_folder = None
    if os.path.exists(ckpt_dir):
        for d in os.listdir(ckpt_dir):
            if model_name in d and 'ETTh1' in d and 'pl96' in d:
                ckpt_name   = os.path.join(ckpt_dir, d, 'checkpoint.pth')
                ckpt_folder = d
                break

    # 从文件夹名自动解析 d_model / n_heads / e_layers / d_ff
    # 格式: ..._dm256_nh4_el2_dl1_df256_...
    import re
    def parse_int(key, folder, default):
        m = re.search(rf'{key}(\d+)', folder or '')
        return int(m.group(1)) if m else default

    dm = parse_int('dm', ckpt_folder, 512)
    nh = parse_int('nh', ckpt_folder, 8)
    el = parse_int('el', ckpt_folder, 3)
    df = parse_int('df', ckpt_folder, 512)
    print(f"  配置: d_model={dm} n_heads={nh} e_layers={el} d_ff={df}")

    class Cfg:
        seq_len = SEQ_LEN; pred_len = PRED_LEN; label_len = 48
        enc_in = N_VARS; dec_in = N_VARS; c_out = N_VARS
        d_model = dm; n_heads = nh; e_layers = el; d_layers = 1
        d_ff = df; factor = 1; dropout = 0.1
        embed = 'timeF'; freq = 'h'; activation = 'gelu'
        output_attention = False; distil = True; mix = True
        moving_avg = 25; top_k = 5; num_kernels = 6
        expand = 2; d_conv = 4; individual = False
        patch_len = 16; stride = 8
        top_k_ratio = 1.0; disable_drsm = False; disable_prm = True
        task_name = "long_term_forecast"
        features = "M"
        target = "OT"
        inverse = False
        use_amp = False

    if model_name == 'iTransformer':
        from models.iTransformer import Model
    elif model_name == 'DRAVP':
        from models.DRAVP import Model
    else:
        raise ValueError(f"未知模型: {model_name}")

    model = Model(Cfg()).to(DEVICE)

    if ckpt_name and os.path.exists(ckpt_name):
        state = torch.load(ckpt_name, map_location=DEVICE)
        model.load_state_dict(state)
        print(f"  已加载 checkpoint: {ckpt_name}")
    else:
        print(f"  [WARN] 未找到 checkpoint，使用随机权重（仅用于测试绘图格式）")

    model.eval()
    preds = []
    with torch.no_grad():
        for x, true in samples:
            x_t    = torch.FloatTensor(x).unsqueeze(0).to(DEVICE)       # (1,96,7)
            mark   = torch.zeros(1, SEQ_LEN, 4).to(DEVICE)
            x_dec  = torch.zeros(1, 48 + PRED_LEN, N_VARS).to(DEVICE)
            mark2  = torch.zeros(1, 48 + PRED_LEN, 4).to(DEVICE)
            out    = model(x_t, mark, x_dec, mark2)                      # (1,96,7)
            pred   = out.squeeze(0).cpu().numpy()                        # (96,7)
            preds.append(pred)

    del model
    torch.cuda.empty_cache() if DEVICE != 'cpu' else None
    return preds


# ── 绘图 ─────────────────────────────────────────────────────
def plot(samples, preds_dravp, preds_itrans):
    n = min(len(samples), 3)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 3.5))
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor('white')

    for i, ax in enumerate(axes[:n]):
        x_hist, true = samples[i]
        hist = x_hist[:, VAR_IDX]          # 历史序列
        t    = true[:PLOT_LEN, VAR_IDX]    # 真实未来值

        # X 轴：历史部分 0~95，预测部分 96~191
        x_h = np.arange(SEQ_LEN)
        x_f = np.arange(SEQ_LEN, SEQ_LEN + PLOT_LEN)

        # 历史背景
        ax.axvspan(0, SEQ_LEN, alpha=0.08, color=COLOR_HIST)
        ax.axvline(x=SEQ_LEN, color='#888780', linewidth=0.8, linestyle='--')

        # 历史曲线
        ax.plot(x_h, hist, color=COLOR_TRUE, linewidth=1.2, alpha=0.5)

        # 真实未来值
        ax.plot(x_f, t, color=COLOR_TRUE, linewidth=1.5,
                label='Ground truth', zorder=3)

        # DRAVP 预测
        if preds_dravp:
            pd_ = preds_dravp[i][:PLOT_LEN, VAR_IDX]
            ax.plot(x_f, pd_, color=COLOR_DRAVP, linewidth=1.5,
                    linestyle='-', label='DRAVP (ours)', zorder=4)

        # iTransformer 预测
        if preds_itrans:
            pi = preds_itrans[i][:PLOT_LEN, VAR_IDX]
            ax.plot(x_f, pi, color=COLOR_ITRANS, linewidth=1.5,
                    linestyle='--', label='iTransformer', zorder=2)

        ax.set_title(f'Sample {i+1}', fontsize=11, fontweight='500')
        ax.set_xlabel('Time steps', fontsize=9)
        if i == 0:
            ax.set_ylabel('Value (normalized)', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.15, linewidth=0.5)

        # 标注区域
        ax.text(SEQ_LEN/2, ax.get_ylim()[0], 'History',
                ha='center', va='bottom', fontsize=8, color='#888780')
        ax.text(SEQ_LEN + PLOT_LEN/2, ax.get_ylim()[0], 'Prediction',
                ha='center', va='bottom', fontsize=8, color='#888780')

    # 统一图例
    handles = [
        mpatches.Patch(color=COLOR_TRUE,   label='Ground truth'),
        mpatches.Patch(color=COLOR_DRAVP,  label='DRAVP (ours)'),
        mpatches.Patch(color=COLOR_ITRANS, label='iTransformer'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3,
               fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, 1.02))

    plt.suptitle('ETTh1 — Prediction vs Ground Truth (pred_len=96)',
                 fontsize=12, fontweight='500', y=1.06)
    plt.tight_layout()
    plt.savefig('prediction_curves.png', dpi=200,
                bbox_inches='tight', facecolor='white')
    print("图已保存: prediction_curves.png")


# ── 主程序 ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("加载数据...")
    samples, scaler = load_test_sample()
    print(f"取得 {len(samples)} 个测试样本")

    print("\n推理 DRAVP...")
    preds_dravp = get_predictions('DRAVP', samples)

    print("\n推理 iTransformer...")
    preds_itrans = get_predictions('iTransformer', samples)

    print("\n绘图...")
    plot(samples, preds_dravp, preds_itrans)