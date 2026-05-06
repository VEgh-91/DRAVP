import os
import sys
import subprocess
import datetime

# ============================================================
# 全局超参数配置
# ============================================================
GPU_ID = "0"
BATCH_SIZE = "16"
EPOCHS = "10"
PATIENCE = "3"
SEQ_LEN = "96"
TOP_K_RATIO = "0.7"

LOG_FILE = os.path.join("logs", "main.log")

# 数据集配置字典 (规避了大量的 if-else)
DATASETS = {
    "ETTh1": {"path": "ETT-small/ETTh1.csv", "data": "ETTh1"},
    "ETTm1": {"path": "ETT-small/ETTm1.csv", "data": "ETTm1"},
    "Weather": {"path": "weather/weather.csv", "data": "custom"},
    "Electricity": {"path": "electricity/electricity.csv", "data": "custom"}
}

PRED_LENS = ["96", "192", "336", "720"]
BASELINES = ["iTransformer", "PatchTST", "DLinear"]

def log_print(msg):
    """打印到控制台，并带上时间戳"""
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_msg = f"[{time_str}] {msg}"
    print(formatted_msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted_msg + "\n")

def run_cmd(model_id, base_args, extra_args=[]):
    """构建并运行命令，将输出重定向到日志文件"""
    cmd = [sys.executable, "-u", "run.py"] + base_args + extra_args
    
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Executing: {' '.join(cmd)}\n")
        f.write(f"{'='*60}\n")
        f.flush()
        
        # 运行命令，合并 stderr 到 stdout，并写入文件
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        
    return result.returncode

def get_base_args(model_id, model_name, dataset_name, pred_len):
    """根据数据集自动生成通用的基础参数"""
    ds_info = DATASETS[dataset_name]
    
    # 针对不同数据集和模型的网络结构大小配置
    # Electricity 维度太高，必须降低隐层维度防 OOM
    if dataset_name == "Electricity" or "noDRSM" in model_id or "noPRM" in model_id:
        e_layers, d_model, d_ff, n_heads = "2", "256", "256", "4"
    else:
        e_layers, d_model, d_ff, n_heads = "3", "512", "512", "8"

    return [
        "--task_name", "long_term_forecast",  # <--- 加上这一行！！！
        "--is_training", "1",
        "--root_path", "./dataset/",
        "--data_path", ds_info["path"],
        "--model_id", model_id,
        "--model", model_name,
        "--data", ds_info["data"],
        "--features", "M",
        "--seq_len", SEQ_LEN,
        "--pred_len", pred_len,
        "--e_layers", e_layers,
        "--d_model", d_model,
        "--d_ff", d_ff,
        "--n_heads", n_heads,
        "--batch_size", BATCH_SIZE,
        "--train_epochs", EPOCHS,
        "--patience", PATIENCE,
        "--gpu", GPU_ID,
        "--use_amp",
        "--num_workers", "0"
    ]

def main():
    # 创建必要目录
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # 初始化结果 CSV (如果不存在)
    csv_path = os.path.join("results", "results_summary.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("model,dataset,pred_len,mse,mae\n")

    log_print("开始实验，详细训练日志写入 logs/main.log")
    log_print("=" * 60)

    # ============================================================
    # 第一阶段：验证DRAVP代码（只跑ETTh1, pred_len=96）
    # ============================================================
    log_print("=== 第一阶段：验证DRAVP代码 ===")
    base_args = get_base_args("DRAVP_ETTh1_pl96_test", "DRAVP", "ETTh1", "96")
    base_args.extend(["--train_epochs", "2"]) # 测试只跑2个epoch
    ret = run_cmd("DRAVP_ETTh1_pl96_test", base_args, extra_args=["--top_k_ratio", TOP_K_RATIO])
    
    if ret != 0:
        log_print("[ERR] 第一阶段验证失败，请检查 logs/main.log 中的报错细节！")
        sys.exit(1)
    log_print("验证通过，继续完整实验...")

    # ============================================================
    # 第二至五阶段：Baseline
    # ============================================================
    for ds_name in ["ETTh1", "ETTm1", "Weather", "Electricity"]:
        log_print(f"=== {ds_name} Baseline ===")
        for pl in PRED_LENS:
            for model_name in BASELINES:
                model_id = f"{model_name}_{ds_name}_pl{pl}"
                log_print(f"运行: {model_id}")
                base_args = get_base_args(model_id, model_name, ds_name, pl)
                run_cmd(model_id, base_args)

    # ============================================================
    # 第六阶段：DRAVP 完整实验
    # ============================================================
    log_print("=== DRAVP 完整实验 ===")
    for ds_name in ["ETTh1", "ETTm1", "Weather", "Electricity"]:
        for pl in PRED_LENS:
            model_id = f"DRAVP_{ds_name}_pl{pl}"
            log_print(f"运行: {model_id}")
            base_args = get_base_args(model_id, "DRAVP", ds_name, pl)
            run_cmd(model_id, base_args, extra_args=["--top_k_ratio", TOP_K_RATIO])

    # ============================================================
    # 第七阶段：消融实验（ETTh1 + Electricity）
    # ============================================================
    log_print("=== 消融实验 ===")
    for ds_name in ["ETTh1", "Electricity"]:
        for pl in PRED_LENS:
            # 消融A：去掉DRSM
            model_id_noDRSM = f"DRAVP_noDRSM_{ds_name}_pl{pl}"
            log_print(f"运行消融(去DRSM): {model_id_noDRSM}")
            base_args = get_base_args(model_id_noDRSM, "DRAVP", ds_name, pl)
            run_cmd(model_id_noDRSM, base_args, extra_args=["--top_k_ratio", TOP_K_RATIO, "--disable_drsm"])

            # 消融B：去掉PRM
            model_id_noPRM = f"DRAVP_noPRM_{ds_name}_pl{pl}"
            log_print(f"运行消融(去PRM): {model_id_noPRM}")
            base_args = get_base_args(model_id_noPRM, "DRAVP", ds_name, pl)
            run_cmd(model_id_noPRM, base_args, extra_args=["--top_k_ratio", TOP_K_RATIO, "--disable_prm"])

    log_print("=" * 60)
    log_print("所有实验运行完毕！")
    log_print("结果文件: results/results_summary.csv")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_print("\n[--] 用户手动中断了批量实验。")