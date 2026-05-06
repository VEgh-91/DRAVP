"""
从 TSlib 的 results/ 目录提取所有实验结果
用法: python extract_results.py
输出: results_table.csv 和 results_table.txt（可直接放进论文）
"""

import os
import re
import csv
from pathlib import Path
from collections import defaultdict

# ── 配置 ──────────────────────────────────────────────────────
RESULTS_DIR = "./results"       # TSlib 默认结果目录
OUTPUT_CSV  = "./results_table.csv"
OUTPUT_TXT  = "./results_table.txt"

MODELS    = ["iTransformer", "PatchTST", "DLinear", "DRAVP",
             "DRAVP_noDRSM", "DRAVP_noPRM"]
DATASETS  = ["ETTh1", "ETTm1", "Weather", "Electricity"]
PRED_LENS = [96, 192, 336, 720]

# ── 读取结果 ──────────────────────────────────────────────────
def find_metrics(folder_path):
    """在 TSlib 的结果文件夹里找 MSE 和 MAE"""
    metrics_file = os.path.join(folder_path, "metrics.npy")
    result_file  = os.path.join(folder_path, "result_long_term_forecast.txt")

    # 优先读 txt 文件（TSlib 标准输出）
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            content = f.read()
        mse = re.search(r"mse[:\s]+([\d.]+)", content)
        mae = re.search(r"mae[:\s]+([\d.]+)", content)
        if mse and mae:
            return float(mse.group(1)), float(mae.group(1))

    # 备用：读 npy 文件
    if os.path.exists(metrics_file):
        import numpy as np
        m = np.load(metrics_file)
        # TSlib metrics 顺序: mae, mse, rmse, mape, mspe
        return float(m[1]), float(m[0])   # mse, mae

    return None, None


def scan_results():
    """扫描 results/ 目录，匹配所有实验文件夹"""
    data = {}   # data[(model, dataset, pred_len)] = (mse, mae)

    if not os.path.exists(RESULTS_DIR):
        print(f"[ERR] 找不到 {RESULTS_DIR} 目录")
        print("      TSlib 的结果默认存在这里，请确认路径正确")
        return data

    entries = os.listdir(RESULTS_DIR)
    print(f"找到 {len(entries)} 个结果文件夹\n")

    for entry in sorted(entries):
        folder = os.path.join(RESULTS_DIR, entry)
        if not os.path.isdir(folder):
            continue

        # 从文件夹名解析 model / dataset / pred_len
        # 典型格式: DRAVP_ETTh1_pl96_... 或 iTransformer_ETTh1_96_...
        matched_model   = None
        matched_dataset = None
        matched_pl      = None

        for m in MODELS:
            if entry.startswith(m):
                matched_model = m
                break
        if not matched_model:
            continue

        for ds in DATASETS:
            if ds.lower() in entry.lower():
                matched_dataset = ds
                break

        pl_match = re.search(r"[_\-](\d+)(?:[_\-]|$)", entry[len(matched_model):])
        if pl_match:
            pl_candidate = int(pl_match.group(1))
            if pl_candidate in PRED_LENS:
                matched_pl = pl_candidate

        if not all([matched_model, matched_dataset, matched_pl]):
            # 尝试更宽松的匹配
            numbers = re.findall(r'\d+', entry)
            for n in numbers:
                if int(n) in PRED_LENS:
                    matched_pl = int(n)
                    break

        if not all([matched_model, matched_dataset, matched_pl]):
            continue

        mse, mae = find_metrics(folder)
        if mse is None:
            continue

        key = (matched_model, matched_dataset, matched_pl)
        # 如果同一配置有多个结果，保留最新的（最后一次训练）
        data[key] = (mse, mae)
        print(f"  {matched_model:<16} {matched_dataset:<12} pl={matched_pl:<4} "
              f"MSE={mse:.4f}  MAE={mae:.4f}")

    return data


# ── 生成表格 ──────────────────────────────────────────────────
def make_tables(data):
    if not data:
        print("\n[ERR] 没有找到任何结果，请检查：")
        print("  1. results/ 目录是否存在")
        print("  2. 每个子文件夹里是否有 result_long_term_forecast.txt")
        print("  3. 如果用的是 .npy，需要 pip install numpy")
        return

    # ── 主结果表 ─────────────────────────────────────────────
    main_models = ["iTransformer", "PatchTST", "DLinear", "DRAVP"]

    lines = []
    lines.append("=" * 100)
    lines.append("TABLE 1  Main Results  (lower is better, * = best per column)")
    lines.append("=" * 100)

    # 表头
    header = f"{'Model':<18}"
    for ds in DATASETS:
        for pl in PRED_LENS:
            header += f"  {ds[:3]}-{pl:<3}"
    lines.append(header)
    lines.append("-" * 100)

    for model in main_models:
        row = f"{model:<18}"
        for ds in DATASETS:
            for pl in PRED_LENS:
                val = data.get((model, ds, pl))
                if val:
                    # 检查是否是此列最优
                    col_vals = [data.get((m, ds, pl), (999,))[0]
                                for m in main_models
                                if data.get((m, ds, pl))]
                    best = val[0] == min(col_vals)
                    s = f"{val[0]:.3f}"
                    row += f"  {'*'+s if best else ' '+s}"
                else:
                    row += "    - "
        lines.append(row)

    # 平均提升
    lines.append("-" * 100)
    lines.append("\nAverage MSE improvement of DRAVP vs iTransformer:")
    for ds in DATASETS:
        improvements = []
        for pl in PRED_LENS:
            base = data.get(("iTransformer", ds, pl))
            ours = data.get(("DRAVP", ds, pl))
            if base and ours and base[0] > 0:
                improvements.append((base[0] - ours[0]) / base[0] * 100)
        if improvements:
            avg = sum(improvements) / len(improvements)
            direction = "▼" if avg > 0 else "▲"
            print_val = abs(avg)
            lines.append(f"  {ds:<12}:  {direction} {print_val:.2f}%"
                         + (" (DRAVP better)" if avg > 0 else " (DRAVP worse)"))

    # ── 消融实验表 ───────────────────────────────────────────
    lines.append("\n" + "=" * 80)
    lines.append("TABLE 2  Ablation Study  (ETTh1 & Electricity)")
    lines.append("=" * 80)

    ablation_models = {
        "iTransformer":  "Backbone only   ",
        "DRAVP_noDRSM":  "w/o DRSM        ",
        "DRAVP_noPRM":   "w/o PRM         ",
        "DRAVP":         "Full model      ",
    }
    abl_datasets = ["ETTh1", "Electricity"]
    abl_pls      = [96, 192, 336, 720]

    hdr = f"{'Configuration':<20}"
    for ds in abl_datasets:
        for pl in abl_pls:
            hdr += f"  {ds[:3]}-{pl:<3}"
    lines.append(hdr)
    lines.append("-" * 80)

    for model, label in ablation_models.items():
        row = f"{label:<20}"
        for ds in abl_datasets:
            for pl in abl_pls:
                val = data.get((model, ds, pl))
                if val:
                    col_vals = [data.get((m, ds, pl), (999,))[0]
                                for m in ablation_models
                                if data.get((m, ds, pl))]
                    best = val[0] == min(col_vals) if col_vals else False
                    s = f"{val[0]:.3f}"
                    row += f"  {'*'+s if best else ' '+s}"
                else:
                    row += "    - "
        lines.append(row)

    lines.append("=" * 80)

    # ── 输出 ─────────────────────────────────────────────────
    output = "\n".join(lines)
    print("\n" + output)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(output)

    # 写 CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "dataset", "pred_len", "mse", "mae"])
        for (model, ds, pl), (mse, mae) in sorted(data.items()):
            writer.writerow([model, ds, pl, f"{mse:.6f}", f"{mae:.6f}"])

    print(f"\n结果已保存:")
    print(f"  CSV  →  {OUTPUT_CSV}")
    print(f"  表格 →  {OUTPUT_TXT}")


# ── 入口 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("扫描 TSlib results/ 目录...\n")
    data = scan_results()
    make_tables(data)