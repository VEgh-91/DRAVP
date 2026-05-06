"""
TSlib 注册补丁 — 使用说明
=========================

把 DRAVP.py 放入 TSlib 的 models/ 目录后，
在 exp/exp_long_term_forecasting.py 里找到模型字典，
加入以下两行（通常在文件开头的 import 区和 _build_model 方法里）：

─── 第1步：在 exp_long_term_forecasting.py 顶部 import 区加入 ───

    from models import DRAVP

─── 第2步：在 _build_model 方法的 model_dict 字典里加入 ──────────

    model_dict = {
        ...现有模型...
        'DRAVP': DRAVP,
    }

─── 第3步：在 configs（argparse）里注册新参数 ────────────────────

在 run.py 的 argparse 区块加入：

    parser.add_argument('--top_k_ratio', type=float, default=0.7,
                        help='DRAVP: fraction of variates to keep (0~1)')
    parser.add_argument('--disable_drsm', action='store_true',
                        help='DRAVP ablation: replace DRSM with random scores')
    parser.add_argument('--disable_prm', action='store_true',
                        help='DRAVP ablation: disable PRM restoration module')

─── 验证注册成功 ────────────────────────────────────────────────

    python run.py --model DRAVP --data ETTh1 \
        --seq_len 96 --pred_len 96 \
        --train_epochs 1 --batch_size 16

─── 消融实验调用示例 ────────────────────────────────────────────

    # 消融A：去掉 DRSM（随机评分）
    python run.py --model DRAVP ... --disable_drsm

    # 消融B：去掉 PRM（不还原被剪枝变量）
    python run.py --model DRAVP ... --disable_prm

    # 完整模型
    python run.py --model DRAVP ... --top_k_ratio 0.7
"""

# 以下是可以直接运行的自动注册脚本
# 用法: python register_dravp.py（在TSlib根目录下运行）

import os
import shutil
import re

def register():
    # 1. 复制模型文件
    # src = "DRAVP.py"
    # dst = "models/DRAVP.py"
    # if not os.path.exists(src):
    #     print(f"[ERR] 找不到 {src}，请确认 DRAVP.py 在当前目录")
    #     return
    # shutil.copy(src, dst)
    # print(f"[OK]  复制 {src} -> {dst}")

    # 2. 修改 models/__init__.py
    init_path = "models/__init__.py"
    with open(init_path, "r") as f:
        content = f.read()

    if "DRAVP" not in content:
        content += "\nfrom models import DRAVP\n"
        with open(init_path, "w") as f:
            f.write(content)
        print(f"[OK]  已将 DRAVP 注册到 {init_path}")
    else:
        print(f"[--]  DRAVP 已存在于 {init_path}，跳过")

    # 3. 修改 exp/exp_long_term_forecasting.py 的 model_dict
    exp_path = "exp/exp_long_term_forecasting.py"
    with open(exp_path, "r") as f:
        exp_content = f.read()

    if "'DRAVP'" not in exp_content:
        # 在 model_dict 末尾加入 DRAVP
        exp_content = re.sub(
            r"(model_dict\s*=\s*\{[^}]+)",
            r"\1    'DRAVP': DRAVP,\n        ",
            exp_content,
            count=1
        )
        with open(exp_path, "w") as f:
            f.write(exp_content)
        print(f"[OK]  已将 DRAVP 加入 {exp_path} 的 model_dict")
    else:
        print(f"[--]  DRAVP 已存在于 model_dict，跳过")

    # 4. 修改 run.py 加入新参数
    run_path = "run.py"
    with open(run_path, "r") as f:
        run_content = f.read()

    new_args = """
# DRAVP 专用参数
parser.add_argument('--top_k_ratio', type=float, default=0.7,
                    help='DRAVP: fraction of variates to keep')
parser.add_argument('--disable_drsm', action='store_true',
                    help='DRAVP ablation: use random scores instead of DRSM')
parser.add_argument('--disable_prm', action='store_true',
                    help='DRAVP ablation: disable PRM restoration')
"""
    if "top_k_ratio" not in run_content:
        # 插在 parse_args 之前
        run_content = run_content.replace(
            "args = parser.parse_args()",
            new_args + "\nargs = parser.parse_args()"
        )
        with open(run_path, "w") as f:
            f.write(run_content)
        print(f"[OK]  已将 DRAVP 参数加入 {run_path}")
    else:
        print(f"[--]  参数已存在于 {run_path}，跳过")

    print("\n注册完成！运行以下命令验证：")
    print("  bash scripts/quick_test.sh")

if __name__ == "__main__":
    register()
