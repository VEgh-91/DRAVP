#!/bin/bash
# VarDrop baseline — ETTm1  (pred_len: 96/192/336/720)
export CUDA_VISIBLE_DEVICES=0

for PRED_LEN in 96 192 336 720; do
  EXP_ID="VarDrop_ETTm1_pl${PRED_LEN}"
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ETT-small/ \
    --data_path  ETTm1.csv \
    --model_id   $EXP_ID \
    --model      iTransformer_VarDrop \
    --data       ETTm1 \
    --features   M \
    --seq_len    96 \
    --label_len  48 \
    --pred_len   $PRED_LEN \
    --e_layers   2 \
    --d_layers   1 \
    --factor     1 \
    --enc_in     7 \
    --dec_in     7 \
    --c_out      7 \
    --d_model    512 \
    --d_ff       512 \
    --n_heads    8 \
    --dropout    0.1 \
    --des        'Exp' \
    --itr        1 \
    --train_epochs 10 \
    --patience   3 \
    --batch_size 16 \
    --learning_rate 0.0001 \
    --use_norm   1 \
    --vardrop_k  3 \
    --vardrop_gs 1 \
    2>&1 | tee logs/$EXP_ID.log
  echo ">>> Finished pred_len=$PRED_LEN"
done
echo "=== All ETTm1 VarDrop runs complete ==="
