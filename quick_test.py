import os
import sys
import subprocess

def print_header(title):
    print("=" * 30)
    print(f"  {title}")
    print("=" * 30)

def main():
    print_header("Environment Check")

    # 1. 检查 Python 环境 (sys.executable 保证了调用的是当前的虚拟环境)
    print(f"[OK]  Python 解释器路径: {sys.executable}")
    print(f"[OK]  Python 版本: {sys.version.split()[0]}")

    # 2. 检查 PyTorch + CUDA
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[OK]  GPU 可用: {gpu_name}")
        else:
            print("[ERR] 发现 PyTorch，但 CUDA 不可用。")
            print("      请检查你的显卡驱动或 PyTorch 的 GPU 版本安装是否正确。")
            sys.exit(1)
    except ImportError:
        print("[ERR] 未检测到 PyTorch 环境。")
        print("      请确保你已经激活了虚拟环境 (.venv) 并且安装了 torch。")
        sys.exit(1)

    # 3. 检查数据集
    dataset_path = os.path.join("dataset", "ETT-small", "ETTh1.csv")
    if not os.path.exists(dataset_path):
        print(f"[ERR] 缺少数据集: {dataset_path}")
        print("      请从 TSlib 官方仓库下载数据集放到对应位置。")
        sys.exit(1)
    print("[OK]  数据集已就绪")

    # 4. 检查模型文件
    model_path = os.path.join("models", "DRAVP.py")
    if not os.path.exists(model_path):
        print(f"[ERR] 缺少模型文件: {model_path}")
        print("      请确保 DRAVP.py 已经放在 models/ 目录下。")
        sys.exit(1)
    print("[OK]  DRAVP.py 存在")

    print("\n")
    print_header("Quick Training Test (2 epochs)")

    # 构建训练命令列表 (使用 sys.executable 确保环境一致)
    cmd = [
        sys.executable, "-u", "run.py",
        "--is_training", "1",
        "--root_path", "./dataset/",
        "--data_path", "ETT-small/ETTh1.csv",
        "--model_id", "quick_test",
        "--model", "DRAVP",
        "--data", "ETTh1",
        "--features", "M",
        "--seq_len", "96",
        "--pred_len", "96",
        "--e_layers", "2",
        "--d_model", "256",
        "--d_ff", "256",
        "--n_heads", "4",
        "--batch_size", "16",
        "--train_epochs", "2",
        "--patience", "2",
        "--gpu", "0",
        "--use_amp",
        "--top_k_ratio", "0.7"
    ]

    # 执行命令并实时输出日志
    try:
        result = subprocess.run(cmd)
        if result.returncode == 0:
            print("\n[OK]  快速测试通过！网络前向和反向传播正常。")
        else:
            print("\n[ERR] 训练中止，请检查上方的报错信息。")
            print("常见排错指南：")
            print("  1. Import 错误 -> 检查 DRAVP.py 中的依赖是否写对")
            print("  2. CUDA Out of Memory (OOM) -> 把上方 cmd 列表里的 --d_model 改成 128")
            print("  3. 张量维度不对齐 -> 检查 PRM 模块重建后的特征维度是否和标签维度一致")
    except KeyboardInterrupt:
        print("\n[--]  用户手动中断了测试。")
    except Exception as e:
        print(f"\n[ERR] 启动 run.py 失败: {e}")

if __name__ == "__main__":
    main()