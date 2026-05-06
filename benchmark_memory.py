# benchmark_memory.py
# 测量论文中5个模型的 GPU 显存占用对比
# iTransformer | PatchTST | DLinear | VarDrop | DRAVP
#
# 用法（在 TSlib 根目录）:
#   python benchmark_memory.py                        # 默认 ETTh1, pred_len=96
#   python benchmark_memory.py --enc_in 321           # Electricity
#   python benchmark_memory.py --pred_len 720         # 长预测
#   python benchmark_memory.py --models iTransformer DLinear  # 只测指定模型

import argparse
import types
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── 公共配置构造 ─────────────────────────────────────────────────────────
def make_cfg(enc_in, pred_len, seq_len=96):
    return types.SimpleNamespace(
        # 基础
        seq_len=seq_len, pred_len=pred_len, label_len=48,
        enc_in=enc_in, dec_in=enc_in, c_out=enc_in,
        # 模型结构
        d_model=512, d_ff=512, n_heads=8,
        e_layers=2, d_layers=1, factor=1,
        dropout=0.1, embed='timeF', freq='h',
        activation='gelu', use_norm=True,
        output_attention=False, distil=True,
        task_name='long_term_forecast', num_workers=0,
        # DLinear
        individual=False, moving_avg=25,
        # PatchTST
        patch_len=16, stride=8,
        fc_dropout=0.1, head_dropout=0.0,
        padding_patch='end', revin=1, affine=0,
        subtract_last=0, decomposition=0, kernel_size=25,
        # iTransformer extras
        channel_independence=1,
        decomp_method='moving_avg',
        down_sampling_layers=0, down_sampling_window=1,
        down_sampling_method=None,
        seg_len=96,
        # misc
        expand=2, d_conv=4,
        num_kernels=6, top_k=5,
        p_hidden_dims=[128, 128], p_hidden_layers=2,
        # VarDrop
        vardrop_k=3, vardrop_gs=1,
        # DRAVP
        top_k_ratio=0.7, disable_drsm=False, disable_prm=False,
    )


# ── 模型加载 ─────────────────────────────────────────────────────────────
def load_model(name, cfg, device):
    if name == 'iTransformer':
        from models.iTransformer import Model
    elif name == 'PatchTST':
        from models.PatchTST import Model
    elif name == 'DLinear':
        from models.DLinear import Model
    elif name == 'VarDrop':
        from models.iTransformer_VarDrop import Model
    elif name == 'DRAVP':
        from models.DRAVP import Model
    else:
        raise ValueError(f"未知模型: {name}")
    return Model(cfg).to(device)


# ── 显存测量 ─────────────────────────────────────────────────────────────
def measure_memory(model, x_enc, x_mark_enc, x_dec, x_mark_dec, train=True):
    device = x_enc.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    if train:
        model.train()
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        out.mean().backward()
    else:
        model.eval()
        with torch.no_grad():
            out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)

    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    model.zero_grad(set_to_none=True)
    return peak / 1024 ** 2  # MB


# ── 主流程 ───────────────────────────────────────────────────────────────
def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("[WARN] 未检测到 CUDA GPU，无法测量显存")
        return

    cfg = make_cfg(enc_in=args.enc_in, pred_len=args.pred_len,
                   seq_len=args.seq_len)
    B, T, N, H, L = args.batch_size, args.seq_len, args.enc_in, args.pred_len, 48

    x_enc      = torch.randn(B, T,   N, device=device)
    x_mark_enc = torch.randn(B, T,   4, device=device)
    x_dec      = torch.randn(B, L+H, N, device=device)
    x_mark_dec = torch.randn(B, L+H, 4, device=device)

    results = []

    print(f"\n{'='*68}")
    print(f"  显存基准测试  enc_in={N}  seq_len={T}  pred_len={H}  batch={B}")
    print(f"{'='*68}")
    print(f"  {'模型':<24} {'参数量':>10}  {'推理(MB)':>10}  {'训练(MB)':>10}")
    print(f"  {'-'*56}")

    for name in args.models:
        try:
            model = load_model(name, cfg, device)
            n_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)

            # 预热
            model.eval()
            with torch.no_grad():
                try:
                    model(x_enc, x_mark_enc, x_dec, x_mark_dec)
                except Exception:
                    pass

            infer_mb = measure_memory(model, x_enc, x_mark_enc,
                                      x_dec, x_mark_dec, train=False)
            train_mb = measure_memory(model, x_enc, x_mark_enc,
                                      x_dec, x_mark_dec, train=True)

            label = 'VarDrop(iTrans)' if name == 'VarDrop' else name
            print(f"  {label:<24} {n_params:>10,}  {infer_mb:>10.1f}  {train_mb:>10.1f}")
            results.append((name, n_params, infer_mb, train_mb))

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  {name:<24} ERROR: {e}")

    print(f"{'='*68}")

    # 以 iTransformer 为基准输出相对比
    base = next((r for r in results if r[0] == 'iTransformer'), None)
    if base and len(results) > 1:
        print(f"\n  相对 iTransformer 训练显存倍率：")
        for name, _, _, train_mb in results:
            ratio = train_mb / base[3] if base[3] > 0 else float('nan')
            bar = '█' * int(ratio * 10)
            print(f"    {name:<24} {ratio:.2f}x  {bar}")
    print()


if __name__ == '__main__':
    ALL = ['iTransformer', 'PatchTST', 'DLinear', 'VarDrop', 'DRAVP']

    parser = argparse.ArgumentParser(description='GPU Memory Benchmark')
    parser.add_argument('--enc_in',     type=int, default=7,
                        help='variate数: 7=ETTh1/ETTm1  321=Electricity')
    parser.add_argument('--pred_len',   type=int, default=96)
    parser.add_argument('--seq_len',    type=int, default=96)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--models',     nargs='+', default=ALL, choices=ALL,
                        help='指定要测的模型，默认全部5个')
    args = parser.parse_args()
    run(args)