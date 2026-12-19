#!/bin/bash
# 独立会话里跑完 5 折。由 setsid 启动，关闭 Cursor / SSH 不会收到 SIGHUP。
# 这一版是早停、低学习率的新训练，输出目录和日志都与 5e-4 / 200 轮那次分开。
set -euo pipefail
LOGDIR=/home/sun/Documents/DLBCL/logs/finetune_train
mkdir -p "$LOGDIR"
exec >> "$LOGDIR/driver_es.log" 2>&1
echo $$ > "$LOGDIR/train.pid"
trap '' HUP

export nnUNet_raw="/home/sun/Documents/DLBCL/autoPET/nnUNet_raw"
export nnUNet_preprocessed="/home/sun/Documents/DLBCL/autoPET/nnUNet_preprocessed"
export nnUNet_results="/home/sun/Documents/DLBCL/autoPET/nnUNet_results"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

TRAIN=/home/sun/miniconda3/envs/autopet/bin/nnUNetv2_train
PY=/home/sun/miniconda3/envs/autopet/bin/python
WEIGHTS=/home/sun/Documents/DLBCL/autoPET/Dataset222_AutoPETIII_2024/autoPET3_Trainer__nnUNetResEncUNetLPlansMultiTalent__3d_fullres_bs3
OUTROOT="$nnUNet_results/Dataset501_DLBCL_Lesion/autoPET3_Trainer_DLBCL_ES_LR1e4__nnUNetResEncUNetLPlansMultiTalent__3d_fullres"
TRAINER=autoPET3_Trainer_DLBCL_ES_LR1e4

cd /home/sun/Documents/DLBCL

echo "driver start $(date --iso-8601=seconds) pid $$ ppid $PPID trainer $TRAINER"

fold_complete() {
  local log
  log=$(ls -t "$OUTROOT/fold_$1"/training_log_*.txt 2>/dev/null | head -1 || true)
  [[ -n "$log" ]] && grep -q "Training done." "$log" && grep -q "Validation complete" "$log"
}

for FOLD in 0 1 2 3 4; do
  echo "START_FOLD $FOLD $(date --iso-8601=seconds)"
  if fold_complete "$FOLD"; then
    echo "SKIP_FOLD $FOLD already validated"
    echo "END_FOLD $FOLD $(date --iso-8601=seconds)"
    continue
  fi

  FOLD_DIR="$OUTROOT/fold_${FOLD}"
  if [[ -f "$FOLD_DIR/checkpoint_latest.pth" || -f "$FOLD_DIR/checkpoint_best.pth" || -f "$FOLD_DIR/checkpoint_final.pth" ]]; then
    # --c 先读 latest。best 更新时先盖过去，避免从更早的轮次接着训。
    "$PY" - "$FOLD_DIR" << 'PY'
import shutil
import sys
from pathlib import Path
import torch
fold = Path(sys.argv[1])
best_path = fold / "checkpoint_best.pth"
latest_path = fold / "checkpoint_latest.pth"
if best_path.is_file():
    best_epoch = int(torch.load(best_path, map_location="cpu", weights_only=False)["current_epoch"])
    latest_epoch = -1
    if latest_path.is_file():
        latest_epoch = int(torch.load(latest_path, map_location="cpu", weights_only=False)["current_epoch"])
    print(f"best_epoch={best_epoch} latest_epoch={latest_epoch}", flush=True)
    if best_epoch > latest_epoch:
        shutil.copy(best_path, latest_path)
        print("copied checkpoint_best.pth over checkpoint_latest.pth", flush=True)
PY
    "$TRAIN" 501 3d_fullres "$FOLD" \
      -tr "$TRAINER" \
      -p nnUNetResEncUNetLPlansMultiTalent \
      --c --val_best
  else
    "$TRAIN" 501 3d_fullres "$FOLD" \
      -tr "$TRAINER" \
      -p nnUNetResEncUNetLPlansMultiTalent \
      -pretrained_weights "$WEIGHTS/fold_${FOLD}/checkpoint_final.pth" \
      --val_best
  fi
  log=$(ls -t "$OUTROOT/fold_${FOLD}"/training_log_*.txt | head -1)
  grep -q "Training done." "$log"
  grep -q "Validation complete" "$log"
  echo "END_FOLD $FOLD $(date --iso-8601=seconds)"
done

OOF=/home/sun/Documents/DLBCL/autoPET/eval/oof_preds_es
rm -rf "$OOF"
mkdir -p "$OOF"
for FOLD in 0 1 2 3 4; do
  find "$OUTROOT/fold_${FOLD}/validation" -maxdepth 1 -name '*.nii.gz' -exec cp -n {} "$OOF/" \;
done
echo "oof files $(find "$OOF" -maxdepth 1 -name '*.nii.gz' | wc -l)"

"$PY" /home/sun/Documents/DLBCL/scripts/finetune/evaluate_finetune.py \
  --labels "$nnUNet_raw/Dataset501_DLBCL_Lesion/labelsTr" \
  --predictions "$OOF" \
  --images "$nnUNet_raw/Dataset501_DLBCL_Lesion/imagesTr" \
  --out-csv /home/sun/Documents/DLBCL/autoPET/eval/finetune_es_oof_metrics.csv \
  --compare-csv /home/sun/Documents/DLBCL/autoPET/eval/zeroshot_metrics.csv \
  --out-json /home/sun/Documents/DLBCL/autoPET/eval/zeroshot_vs_finetune_es.json \
  --out-png /home/sun/Documents/DLBCL/autoPET/eval/finetune_es_bland_altman.png
echo "EVAL_DONE $(date --iso-8601=seconds)"
