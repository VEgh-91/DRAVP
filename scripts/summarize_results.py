"""
结果汇总脚本 — 自动生成论文表格
用法: python scripts/summarize_results.py
输出: results/table_main.txt, results/table_ablation.txt
"""
import csv
import os
from collections import defaultdict

RESULT_FILE = "./results/results_summary.csv"
DATASETS    = ["ETTh1", "ETTm1", "Weather", "Electricity"]
PRED_LENS   = [96, 192, 336, 720]
BASELINES   = ["iTransformer", "PatchTST", "DLinear", "TimesNet", "Crossformer"]
OUR_MODEL   = "DRAVP"
ABLATIONS   = {
    "DRAVP":             "Full model",
    "DRAVP_no_drsm":     "w/o DRSM",
    "DRAVP_no_prm":      "w/o PRM",
    "iTransformer":      "Backbone only",
}

# ── 读取结果 ──────────────────────────────────────────────────
results = defaultdict(dict)  # results[model][dataset][pred_len] = (mse, mae)

with open(RESULT_FILE) as f:
    reader = csv.DictReader(f)
    for row in reader:
        model    = row["model"]
        dataset  = row["dataset"]
        pred_len = int(row["pred_len"])
        try:
            mse = float(row["mse"])
            mae = float(row["mae"])
        except (ValueError, KeyError):
            continue
        if dataset not in results[model]:
            results[model][dataset] = {}
        results[model][dataset][pred_len] = (mse, mae)

# ── 工具函数 ──────────────────────────────────────────────────
def fmt(val, bold=False):
    """格式化数字，最优值加*标记"""
    if val is None:
        return "  -   "
    s = f"{val:.3f}"
    return f"*{s}*" if bold else f" {s} "

def is_best(model, dataset, pred_len, metric_idx, all_models):
    """判断当前模型在此设置下是否最优"""
    vals = []
    for m in all_models:
        v = results.get(m, {}).get(dataset, {}).get(pred_len)
        if v:
            vals.append(v[metric_idx])
    if not vals:
        return False
    cur = results.get(model, {}).get(dataset, {}).get(pred_len)
    if cur is None:
        return False
    return cur[metric_idx] == min(vals)

# ── 主结果表 ──────────────────────────────────────────────────
all_models = BASELINES + [OUR_MODEL]

lines = []
lines.append("=" * 90)
lines.append("TABLE 1: Main Results (MSE / MAE, lower is better, * = best)")
lines.append("=" * 90)

header = f"{'Model':<16}"
for ds in DATASETS:
    for pl in PRED_LENS:
        header += f"  {ds[:4]}-{pl:<3}"
lines.append(header)
lines.append("-" * 90)

for model in all_models:
    row = f"{model:<16}"
    for ds in DATASETS:
        for pl in PRED_LENS:
            val = results.get(model, {}).get(ds, {}).get(pl)
            if val:
                best_mse = is_best(model, ds, pl, 0, all_models)
                row += f"  {fmt(val[0], best_mse)}"
            else:
                row += "    -  "
    lines.append(row)

lines.append("=" * 90)

# 平均提升计算
lines.append("\nAverage MSE improvement of DRAVP over iTransformer:")
for ds in DATASETS:
    impr_vals = []
    for pl in PRED_LENS:
        base = results.get("iTransformer", {}).get(ds, {}).get(pl)
        ours = results.get(OUR_MODEL, {}).get(ds, {}).get(pl)
        if base and ours and base[0] > 0:
            impr_vals.append((base[0] - ours[0]) / base[0] * 100)
    if impr_vals:
        avg = sum(impr_vals) / len(impr_vals)
        lines.append(f"  {ds:<12}: {avg:+.2f}%")

# ── 消融实验表 ────────────────────────────────────────────────
lines.append("\n" + "=" * 70)
lines.append("TABLE 2: Ablation Study (ETTh1 & Electricity)")
lines.append("=" * 70)

ablation_models = ["iTransformer", "DRAVP_no_drsm", "DRAVP_no_prm", "DRAVP"]
ablation_datasets = ["ETTh1", "Electricity"]

abl_header = f"{'Configuration':<22}"
for ds in ablation_datasets:
    for pl in [96, 336, 720]:
        abl_header += f"  {ds[:4]}-{pl:<3}"
lines.append(abl_header)
lines.append("-" * 70)

labels = {
    "iTransformer":  "Backbone only   ",
    "DRAVP_no_drsm": "w/o DRSM        ",
    "DRAVP_no_prm":  "w/o PRM         ",
    "DRAVP":         "Full model (ours)",
}

for model in ablation_models:
    row = f"{labels.get(model, model):<22}"
    for ds in ablation_datasets:
        for pl in [96, 336, 720]:
            val = results.get(model, {}).get(ds, {}).get(pl)
            if val:
                best = is_best(model, ds, pl, 0, ablation_models)
                row += f"  {fmt(val[0], best)}"
            else:
                row += "    -  "
    lines.append(row)

lines.append("=" * 70)

# ── 输出 ─────────────────────────────────────────────────────
os.makedirs("./results", exist_ok=True)
output = "\n".join(lines)
print(output)

with open("./results/tables.txt", "w") as f:
    f.write(output)

print("\n表格已保存至 results/tables.txt")
