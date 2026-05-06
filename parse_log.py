"""
从训练日志提取各模型效率数据
用法: python extract_efficiency.py
输出: efficiency_table.txt
"""

import re
from collections import defaultdict

LOG_FILE = 'logs/main.log'

# 要统计的模型和数据集
TARGET_MODELS   = ['iTransformer', 'PatchTST', 'DLinear', 'DRAVP']
TARGET_DATASET  = 'ETTh1'
TARGET_PRED_LEN = '96'

# ── 解析日志 ──────────────────────────────────────────────────
def parse_log(log_path):
    with open(log_path, encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # 按实验块切分：每次"运行: ModelName"开始一个新块
    # 同时识别 DRAVP 的完整实验块（第六阶段）
    results = {}

    # 找所有 "运行: MODEL_DATASET_plPRED" 行的位置
    run_pattern = re.compile(r'运行: (\w+)_(\w+)_pl(\d+)')
    mse_pattern = re.compile(r'mse:([\d.]+)')
    # cost time per iter: 从 "Epoch: N, Steps: S |" 行提取
    # TSlib 打印格式: "Epoch: 1, Steps: 529 | Train Loss: 0.xxx Vali Loss: ..."
    # 速度从 "speed: X.Xs/iter" 或直接计算 cost_time / steps

    # 更可靠：找 "iters/epoch" 和 "cost time"
    # TSlib 实际打印: "Epoch: 1, cost time: 13.6562"  <-- 每 epoch 耗时
    # steps per epoch 从 "Steps: NNN" 提取

    lines = content.split('\n')

    current_model   = None
    current_dataset = None
    current_pl      = None
    epoch_times     = []
    epoch_steps     = []

    for line in lines:
        line = line.strip()

        # 检测新实验开始
        m = run_pattern.search(line)
        if m:
            # 保存上一个实验的数据
            if current_model and epoch_times and epoch_steps:
                key = (current_model, current_dataset, current_pl)
                avg_step_ms = compute_avg_ms(epoch_times, epoch_steps)
                if avg_step_ms:
                    results[key] = avg_step_ms

            current_model   = m.group(1)
            current_dataset = m.group(2)
            current_pl      = m.group(3)
            epoch_times  = []
            epoch_steps  = []
            continue

        # 提取 epoch 耗时和 steps
        # 格式1: "Epoch: 1, Steps: 529 | Train Loss: ..."
        # 格式2: "Epoch: 1 cost time: 13.66"
        step_m = re.search(r'Steps:\s*(\d+)', line)
        time_m = re.search(r'cost time[:\s]+([\d.]+)', line)

        if step_m:
            epoch_steps.append(int(step_m.group(1)))
        if time_m:
            epoch_times.append(float(time_m.group(1)))

    # 最后一个实验
    if current_model and epoch_times and epoch_steps:
        key = (current_model, current_dataset, current_pl)
        avg_step_ms = compute_avg_ms(epoch_times, epoch_steps)
        if avg_step_ms:
            results[key] = avg_step_ms

    return results


def compute_avg_ms(times, steps):
    """用 cost_time / steps 算每步耗时（ms）"""
    if not times or not steps:
        return None
    # 取最后几个 epoch 的平均（排除第1 epoch 因 warmup 偏慢）
    pairs = list(zip(times, steps))
    if len(pairs) > 1:
        pairs = pairs[1:]   # 跳过第1 epoch
    ms_list = [t / s * 1000 for t, s in pairs if s > 0]
    return sum(ms_list) / len(ms_list) if ms_list else None


# ── 备用：直接搜索日志里的 s/iter 字样 ───────────────────────
def parse_speed_direct(log_path):
    """有些 TSlib 版本直接打印 speed: X.Xs/iter"""
    with open(log_path, encoding='utf-8', errors='ignore') as f:
        content = f.read()

    results = {}
    lines   = content.split('\n')
    current_model   = None
    current_dataset = None
    current_pl      = None
    speeds = []

    run_pattern   = re.compile(r'运行: (\w+)_(\w+)_pl(\d+)')
    speed_pattern = re.compile(r'speed[:\s]+([\d.]+)\s*s/iter', re.IGNORECASE)

    for line in lines:
        m = run_pattern.search(line)
        if m:
            if current_model and speeds:
                key = (current_model, current_dataset, current_pl)
                results[key] = sum(speeds) / len(speeds) * 1000  # 转ms
            current_model   = m.group(1)
            current_dataset = m.group(2)
            current_pl      = m.group(3)
            speeds = []
            continue

        sm = speed_pattern.search(line)
        if sm:
            speeds.append(float(sm.group(1)))

    if current_model and speeds:
        key = (current_model, current_dataset, current_pl)
        results[key] = sum(speeds) / len(speeds) * 1000

    return results


# ── 生成表格 ──────────────────────────────────────────────────
def make_table(results):
    lines = []
    lines.append("Efficiency Comparison — Training Speed (ms/iter)")
    lines.append("Dataset: ETTh1,  Pred Len: 96,  Batch: 16,  GPU: RTX 3060")
    lines.append("=" * 62)
    lines.append(f"{'Model':<18} {'Speed (ms/iter)':<20} {'Relative':<12}")
    lines.append("-" * 62)

    # 取基准（iTransformer）
    base_key  = ('iTransformer', TARGET_DATASET, TARGET_PRED_LEN)
    base_ms   = results.get(base_key)

    rows = []
    for model in TARGET_MODELS:
        key = (model, TARGET_DATASET, TARGET_PRED_LEN)
        ms  = results.get(key)
        rows.append((model, ms))

    for model, ms in rows:
        if ms is None:
            lines.append(f"{model:<18} {'N/A':<20} {'—':<12}")
            continue
        rel = f"{base_ms/ms:.2f}x faster" if (base_ms and model != 'iTransformer') else "baseline"
        lines.append(f"{model:<18} {ms:.1f} ms{'':<14} {rel:<12}")

    lines.append("=" * 62)

    # 跨所有预测长度的平均速度
    lines.append("\nAverage speed across all pred_len (ETTh1):")
    lines.append(f"{'Model':<18} {'96':<10} {'192':<10} {'336':<10} {'720':<10}")
    lines.append("-" * 50)
    for model in TARGET_MODELS:
        row_str = f"{model:<18}"
        for pl in ['96', '192', '336', '720']:
            ms = results.get((model, TARGET_DATASET, pl))
            row_str += f"{f'{ms:.0f}ms' if ms else 'N/A':<10}"
        lines.append(row_str)

    return "\n".join(lines)


# ── 主程序 ───────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"解析日志: {LOG_FILE}\n")

    # 先尝试直接解析 s/iter
    results = parse_speed_direct(LOG_FILE)

    # 如果没有，用 cost_time / steps 计算
    if not any(k[0] in TARGET_MODELS for k in results):
        print("未找到直接速度记录，改用 cost_time/steps 计算...")
        results = parse_log(LOG_FILE)

    if not results:
        print("[ERR] 日志里找不到速度数据")
        print("请手动查看日志里是否有以下格式之一：")
        print("  'speed: 0.026s/iter'")
        print("  'cost time: 13.65'  +  'Steps: 529'")
    else:
        print(f"找到 {len(results)} 条速度记录：")
        for (model, ds, pl), ms in sorted(results.items()):
            print(f"  {model:<18} {ds:<8} pl={pl:<4} {ms:.1f} ms/iter")

        table = make_table(results)
        print("\n" + table)

        with open('efficiency_table.txt', 'w', encoding='utf-8') as f:
            f.write(table)
        print("\n已保存: efficiency_table.txt")