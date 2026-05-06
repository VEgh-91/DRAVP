"""
TSlib 注册补丁 — VarDrop
========================

把以下两个文件放入 TSlib 对应目录后，在 TSlib 根目录运行本脚本：
    layers/VarDrop_kDFH.py          → TSlib/layers/VarDrop_kDFH.py
    models/iTransformer_VarDrop.py  → TSlib/models/iTransformer_VarDrop.py

用法:
    cd <TSlib根目录>
    python register_vardrop.py

─── 手动注册说明（脚本做的事）────────────────────────────────────

第1步：models/__init__.py 末尾加入
    from models import iTransformer_VarDrop

第2步：exp/exp_long_term_forecasting.py 的 model_dict 加入
    'iTransformer_VarDrop': iTransformer_VarDrop,

第3步：run.py 的 argparse 加入
    parser.add_argument('--vardrop_k',  type=int, default=3)
    parser.add_argument('--vardrop_gs', type=int, default=1)

─── 验证注册成功 ──────────────────────────────────────────────────

    python run.py --model iTransformer_VarDrop --data ETTh1 \\
        --seq_len 96 --pred_len 96 --train_epochs 1 --batch_size 16 \\
        --vardrop_k 3 --vardrop_gs 1

─── 消融：关闭剪枝（退化为标准 iTransformer）─────────────────────

    python run.py --model iTransformer_VarDrop ... --vardrop_gs 999
    # gs 远大于 N 时每组全部保留，等价于无剪枝
"""

import os
import re
import shutil

# ── 文件路径 ──────────────────────────────────────────────────────────────
LAYER_SRC   = "layers/VarDrop_kDFH.py"
MODEL_SRC   = "models/iTransformer_VarDrop.py"
INIT_PATH   = "models/__init__.py"
EXP_PATH    = "exp/exp_long_term_forecasting.py"
RUN_PATH    = "run.py"

NEW_ARGS = """
# VarDrop 专用参数
parser.add_argument('--vardrop_k',  type=int, default=3,
                    help='VarDrop k-DFH: number of dominant frequencies for hashing')
parser.add_argument('--vardrop_gs', type=int, default=1,
                    help='VarDrop k-DFH: max variates to keep per group (group size)')
"""

# ── 检查工具 ───────────────────────────────────────────────────────────────
def _check_tslib_root():
    """确认当前目录是 TSlib 根目录"""
    if not os.path.isdir("exp") or not os.path.isfile(RUN_PATH):
        print("[ERR] 请在 Time-Series-Library 根目录下运行本脚本")
        print("      当前目录:", os.getcwd())
        raise SystemExit(1)

def _require_file(path, label):
    if not os.path.isfile(path):
        print(f"[ERR] 找不到 {label}: {path}")
        print(f"      请先将该文件复制到 TSlib 对应目录")
        raise SystemExit(1)

# ── 各步骤 ─────────────────────────────────────────────────────────────────
def step1_check_source_files():
    """确认 VarDrop 源文件已就位"""
    _require_file(LAYER_SRC, "VarDrop_kDFH.py")
    _require_file(MODEL_SRC, "iTransformer_VarDrop.py")
    print("[OK]  源文件检查通过")
    print(f"      {LAYER_SRC}")
    print(f"      {MODEL_SRC}")


def step2_register_init():
    """在 models/__init__.py 注册模型"""
    if not os.path.isfile(INIT_PATH):
        print(f"[WARN] 找不到 {INIT_PATH}，跳过（部分 TSlib 版本不需要此步骤）")
        return

    with open(INIT_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    if "iTransformer_VarDrop" in content:
        print(f"[--]  iTransformer_VarDrop 已存在于 {INIT_PATH}，跳过")
        return

    content += "\nfrom models import iTransformer_VarDrop\n"
    with open(INIT_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[OK]  已将 iTransformer_VarDrop 注册到 {INIT_PATH}")


def step3_register_model_dict():
    """在 exp_long_term_forecasting.py 的 model_dict 加入 VarDrop"""
    if not os.path.isfile(EXP_PATH):
        print(f"[ERR] 找不到 {EXP_PATH}")
        raise SystemExit(1)

    with open(EXP_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    if "'iTransformer_VarDrop'" in content:
        print(f"[--]  iTransformer_VarDrop 已存在于 model_dict，跳过")
        return

    # 在 model_dict 第一个 } 前插入新条目
    patched = re.sub(
        r"(model_dict\s*=\s*\{[^}]+)",
        r"\1    'iTransformer_VarDrop': iTransformer_VarDrop,\n        ",
        content,
        count=1,
    )

    # 同时在文件顶部 import 区加入 import（找到最后一个 from models import 行之后插入）
    if "iTransformer_VarDrop" not in patched.split("model_dict")[0]:
        patched = re.sub(
            r"(from models import \w+\n)",
            r"\1from models import iTransformer_VarDrop\n",
            patched,
            count=1,
        )

    with open(EXP_PATH, "w", encoding="utf-8") as f:
        f.write(patched)
    print(f"[OK]  已将 iTransformer_VarDrop 加入 {EXP_PATH} 的 model_dict")


def step4_register_args():
    """在 run.py 加入 --vardrop_k / --vardrop_gs 参数"""
    if not os.path.isfile(RUN_PATH):
        print(f"[ERR] 找不到 {RUN_PATH}")
        raise SystemExit(1)

    with open(RUN_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    if "vardrop_k" in content:
        print(f"[--]  vardrop 参数已存在于 {RUN_PATH}，跳过")
        return

    # 插在 parse_args() 调用之前
    content = content.replace(
        "args = parser.parse_args()",
        NEW_ARGS + "\nargs = parser.parse_args()",
    )

    with open(RUN_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[OK]  已将 VarDrop 参数加入 {RUN_PATH}")


def step5_create_log_dir():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("scripts/VarDrop", exist_ok=True)
    print("[OK]  logs/ 和 scripts/VarDrop/ 目录已就绪")


def step6_write_scripts():
    """生成实验 shell 脚本"""

    common = dict(
        model="iTransformer_VarDrop",
        features="M",
        enc_in=7,
        seq_len=96,
        label_len=48,
        e_layers=2,
        d_layers=1,
        d_model=512,
        d_ff=512,
        n_heads=8,
        factor=1,
        dropout=0.1,
        vardrop_k=3,
        vardrop_gs=1,
    )

    datasets = {
        "ETTh1": ("ETTh1.csv", "./dataset/ETT-small/", "ETTh1"),
        "ETTm1": ("ETTm1.csv", "./dataset/ETT-small/", "ETTm1"),
    }

    for ds_name, (data_path, root_path, data_flag) in datasets.items():
        lines = [
            "#!/bin/bash",
            f"# VarDrop baseline — {ds_name}  (pred_len: 96/192/336/720)",
            "export CUDA_VISIBLE_DEVICES=0",
            "",
            f'for PRED_LEN in 96 192 336 720; do',
            f'  EXP_ID="VarDrop_{ds_name}_pl${{PRED_LEN}}"',
            "  python -u run.py \\",
            "    --task_name long_term_forecast \\",
            "    --is_training 1 \\",
            f"    --root_path  {root_path} \\",
            f"    --data_path  {data_path} \\",
            '    --model_id   $EXP_ID \\',
            f"    --model      {common['model']} \\",
            f"    --data       {data_flag} \\",
            f"    --features   {common['features']} \\",
            f"    --seq_len    {common['seq_len']} \\",
            f"    --label_len  {common['label_len']} \\",
            "    --pred_len   $PRED_LEN \\",
            f"    --e_layers   {common['e_layers']} \\",
            f"    --d_layers   {common['d_layers']} \\",
            f"    --factor     {common['factor']} \\",
            f"    --enc_in     {common['enc_in']} \\",
            f"    --dec_in     {common['enc_in']} \\",
            f"    --c_out      {common['enc_in']} \\",
            f"    --d_model    {common['d_model']} \\",
            f"    --d_ff       {common['d_ff']} \\",
            f"    --n_heads    {common['n_heads']} \\",
            f"    --dropout    {common['dropout']} \\",
            "    --des        'Exp' \\",
            "    --itr        1 \\",
            "    --train_epochs 10 \\",
            "    --patience   3 \\",
            "    --batch_size 16 \\",
            "    --learning_rate 0.0001 \\",
            "    --use_norm   1 \\",
            f"    --vardrop_k  {common['vardrop_k']} \\",
            f"    --vardrop_gs {common['vardrop_gs']} \\",
            '    2>&1 | tee logs/$EXP_ID.log',
            '  echo ">>> Finished pred_len=$PRED_LEN"',
            "done",
            f'echo "=== All {ds_name} VarDrop runs complete ==="',
        ]

        script_path = f"scripts/VarDrop/{ds_name}.sh"
        with open(script_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(script_path, 0o755)
        print(f"[OK]  生成实验脚本: {script_path}")


# ── 主入口 ─────────────────────────────────────────────────────────────────
def register():
    print("=" * 60)
    print("  VarDrop → TSlib 注册脚本")
    print("=" * 60)

    _check_tslib_root()
    step1_check_source_files()
    step2_register_init()
    step3_register_model_dict()
    step4_register_args()
    step5_create_log_dir()
    step6_write_scripts()

    print()
    print("=" * 60)
    print("  注册完成！终端命令如下：")
    print("=" * 60)
    print()
    print("# ── 快速验证（1 epoch）──────────────────────────────────")
    print("python run.py --model iTransformer_VarDrop --data ETTh1 \\")
    print("    --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \\")
    print("    --task_name long_term_forecast --is_training 1 \\")
    print("    --seq_len 96 --label_len 48 --pred_len 96 \\")
    print("    --enc_in 7 --dec_in 7 --c_out 7 \\")
    print("    --d_model 512 --d_ff 512 --n_heads 8 \\")
    print("    --e_layers 2 --d_layers 1 --features M \\")
    print("    --train_epochs 1 --batch_size 16 --learning_rate 0.0001 \\")
    print("    --vardrop_k 3 --vardrop_gs 1 --use_norm 1 --itr 1")
    print()
    print("# ── 正式实验 ─────────────────────────────────────────────")
    print("bash scripts/VarDrop/ETTh1.sh")
    print("bash scripts/VarDrop/ETTm1.sh")
    print()
    print("# ── 查看日志 ─────────────────────────────────────────────")
    print("tail -f logs/VarDrop_ETTh1_pl96.log")
    print()


if __name__ == "__main__":
    register()
