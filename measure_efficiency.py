"""
效率对比实验脚本
测量各模型在 Electricity 数据集上的训练速度和显存占用
用法: python measure_efficiency.py
输出: efficiency_results.csv 和 efficiency_table.txt
"""

import torch
import time
import os
import sys
import numpy as np
import argparse

# ── 配置 ─────────────────────────────────────────────────────
MODELS    = ['iTransformer', 'PatchTST', 'DLinear', 'DRAVP']
DATASET   = 'Electricity'
SEQ_LEN   = 96
PRED_LEN  = 96
BATCH     = 16
N_VARS    = 321      # Electricity 变量数
N_WARMUP  = 5        # 预热 batch 数（不计入统计）
N_MEASURE = 50       # 正式计时 batch 数

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# ── 构造假数据（不需要真实数据集）────────────────────────────
def make_batch():
    x     = torch.randn(BATCH, SEQ_LEN, N_VARS).to(DEVICE)
    mark  = torch.randn(BATCH, SEQ_LEN, 4).to(DEVICE)
    x_dec = torch.randn(BATCH, PRED_LEN + 48, N_VARS).to(DEVICE)
    mark2 = torch.randn(BATCH, PRED_LEN + 48, 4).to(DEVICE)
    y     = torch.randn(BATCH, PRED_LEN, N_VARS).to(DEVICE)
    return x, mark, x_dec, mark2, y


# ── 构建模型（复用 TSlib 组件）───────────────────────────────
def build_model(model_name):
    sys.path.insert(0, '.')
    
    class Cfg:
        seq_len = SEQ_LEN
        pred_len = PRED_LEN
        label_len = 48
        enc_in = N_VARS
        dec_in = N_VARS
        c_out  = N_VARS
        d_model = 256
        n_heads = 4
        e_layers = 2
        d_layers = 1
        d_ff = 256
        factor = 1
        dropout = 0.1
        embed = 'timeF'
        freq = 'h'
        activation = 'gelu'
        output_attention = False
        distil = True
        mix = True
        moving_avg = 25
        top_k = 5
        num_kernels = 6
        expand = 2
        d_conv = 4
        # DRAVP 专用
        top_k_ratio = 0.7
        disable_drsm = False
        disable_prm = True   # Electricity 用 disable_prm
        
    cfg = Cfg()
    
    if model_name == 'iTransformer':
        from models.iTransformer import Model
    elif model_name == 'PatchTST':
        from models.PatchTST import Model
        cfg.patch_len = 16
        cfg.stride = 8
    elif model_name == 'DLinear':
        from models.DLinear import Model
        cfg.individual = False
    elif model_name == 'DRAVP':
        from models.DRAVP import Model
    else:
        raise ValueError(f"未知模型: {model_name}")
    
    model = Model(cfg).to(DEVICE)
    return model


# ── 测量函数 ─────────────────────────────────────────────────
def measure(model_name):
    print(f"\n测量 {model_name}...")
    
    try:
        model = build_model(model_name)
    except Exception as e:
        print(f"  [ERR] 模型加载失败: {e}")
        return None
    
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.MSELoss()
    scaler    = torch.cuda.amp.GradScaler() if DEVICE != 'cpu' else None
    
    # 预热
    for _ in range(N_WARMUP):
        x, mark, x_dec, mark2, y = make_batch()
        with torch.cuda.amp.autocast(enabled=(DEVICE!='cpu')):
            out = model(x, mark, x_dec, mark2)
            loss = criterion(out, y[:, -PRED_LEN:, :])
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        optimizer.zero_grad()
    
    torch.cuda.synchronize() if DEVICE != 'cpu' else None
    torch.cuda.reset_peak_memory_stats() if DEVICE != 'cpu' else None
    
    # 正式计时
    times = []
    for _ in range(N_MEASURE):
        optimizer.zero_grad()
        x, mark, x_dec, mark2, y = make_batch()
        
        t0 = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=(DEVICE!='cpu')):
            out = model(x, mark, x_dec, mark2)
            loss = criterion(out, y[:, -PRED_LEN:, :])
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize() if DEVICE != 'cpu' else None
        times.append(time.perf_counter() - t0)
    
    # 显存
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2 if DEVICE != 'cpu' else 0
    
    # 参数量
    params = sum(p.numel() for p in model.parameters()) / 1e6
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"  速度:  {avg_time*1000:.1f} ± {std_time*1000:.1f} ms/iter")
    print(f"  显存:  {mem_mb:.0f} MB")
    print(f"  参数量: {params:.2f} M")
    
    del model
    torch.cuda.empty_cache() if DEVICE != 'cpu' else None
    
    return {
        'model':   model_name,
        'ms_iter': avg_time * 1000,
        'ms_std':  std_time * 1000,
        'mem_mb':  mem_mb,
        'params_m': params,
    }


# ── 生成表格 ─────────────────────────────────────────────────
def make_table(records):
    lines = []
    lines.append("TABLE: Efficiency Comparison on Electricity (321 variates, seq=96, pred=96, batch=16)")
    lines.append("="*72)
    lines.append(f"{'Model':<16} {'Speed (ms/iter)':<20} {'GPU Mem (MB)':<16} {'Params (M)':<12}")
    lines.append("-"*72)
    
    base_time = None
    base_mem  = None
    for r in records:
        if r['model'] == 'iTransformer':
            base_time = r['ms_iter']
            base_mem  = r['mem_mb']
    
    for r in records:
        speedup = f"({base_time/r['ms_iter']:.2f}x)" if base_time and r['model']!='iTransformer' else ""
        mem_ratio = f"({r['mem_mb']/base_mem*100:.0f}%)" if base_mem else ""
        lines.append(
            f"{r['model']:<16} "
            f"{r['ms_iter']:.1f}±{r['ms_std']:.1f} {speedup:<8} "
            f"{r['mem_mb']:.0f} {mem_ratio:<6} "
            f"{r['params_m']:.2f}"
        )
    lines.append("="*72)
    return "\n".join(lines)


# ── 主程序 ───────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"设备: {DEVICE}")
    print(f"数据集: {DATASET} ({N_VARS} 变量)")
    print(f"预热 {N_WARMUP} batch，计时 {N_MEASURE} batch\n")
    
    records = []
    for model_name in MODELS:
        r = measure(model_name)
        if r:
            records.append(r)
    
    if records:
        table = make_table(records)
        print("\n" + table)
        
        # 保存
        with open('efficiency_results.txt', 'w') as f:
            f.write(table)
        
        import csv
        with open('efficiency_results.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
        
        print("\n结果已保存: efficiency_results.txt / .csv")
