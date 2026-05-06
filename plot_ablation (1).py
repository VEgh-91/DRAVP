"""
消融实验折线图
输出: ablation_study.png（论文直接用，200dpi）
用法: python plot_ablation.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── 数据 ──────────────────────────────────────────────────────
PRED_LENS = [96, 192, 336, 720]

DATA = {
    'ETTh1': {
        'Backbone only': [0.398, 0.444, 0.493, 0.510],
        'w/o DRSM':      [0.530, 0.566, 0.588, 0.605],
        'w/o PRM':       [0.383, 0.435, 0.488, 0.503],
        'Full model':    [0.387, 0.443, 0.479, 0.488],
    },
    'Electricity (321 vars)': {
        'Backbone only': [0.173, 0.184, 0.202, 0.244],
        'w/o DRSM':      [0.261, 0.260, 0.274, 0.314],
        'w/o PRM':       [0.173, 0.184, 0.203, 0.244],
        'Full model':    [0.220, 0.221, 0.235, 0.282],
    },
}

# ── 样式 ──────────────────────────────────────────────────────
STYLE = {
    'Backbone only': dict(color='#888780', lw=1.5, ls='-',  marker='s', ms=4.5, zorder=2),
    'w/o DRSM':      dict(color='#E24B4A', lw=1.5, ls='--', marker='^', ms=4.5, zorder=3),
    'w/o PRM':       dict(color='#EF9F27', lw=1.5, ls='-',  marker='D', ms=4,   zorder=3),
    'Full model':    dict(color='#1D9E75', lw=2.5, ls='-',  marker='o', ms=5,   zorder=4),
}

# ── 绘图 ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
fig.patch.set_facecolor('white')

for ax, (dataset, curves) in zip(axes, DATA.items()):
    for name, vals in curves.items():
        s = STYLE[name]
        ax.plot(
            PRED_LENS, vals,
            color=s['color'], linewidth=s['lw'], linestyle=s['ls'],
            marker=s['marker'], markersize=s['ms'], zorder=s['zorder'],
            label=name, alpha=0.92
        )

    # 在每条线末端标注数值
    for name, vals in curves.items():
        ax.annotate(
            f'{vals[-1]:.3f}',
            xy=(720, vals[-1]),
            xytext=(6, 0), textcoords='offset points',
            fontsize=8, color=STYLE[name]['color'],
            va='center'
        )

    ax.set_title(dataset, fontsize=12, fontweight='500', pad=8)
    ax.set_xlabel('Prediction length', fontsize=10)
    ax.set_ylabel('MSE', fontsize=10)
    ax.set_xticks(PRED_LENS)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: str(int(x))))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.tick_params(labelsize=9)
    ax.grid(axis='y', alpha=0.15, linewidth=0.6)
    ax.grid(axis='x', alpha=0.08, linewidth=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.set_xlim(80, 780)   # 右侧留出标注空间

# ── 统一图例（放在两图中间下方）────────────────────────────────
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc='lower center',
    ncol=4,
    fontsize=9,
    framealpha=0.9,
    edgecolor='#D3D1C7',
    bbox_to_anchor=(0.5, -0.04),
    handlelength=2.2,
    columnspacing=1.5,
)

plt.suptitle('Ablation Study', fontsize=13, fontweight='500', y=1.02)
plt.tight_layout(rect=[0, 0.08, 1, 1])

output = 'ablation_study.png'
plt.savefig(output, dpi=200, bbox_inches='tight', facecolor='white')
print(f'saved: {output}')
