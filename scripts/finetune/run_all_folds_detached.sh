#!/bin/bash
# 独立会话里跑完 5 折。由 setsid 启动，关闭 Cursor / SSH 不会收到 SIGHUP。
set -euo pipefail
echo $$ > /home/sun/Documents/DLBCL/logs/finetune_train/train.pid
trap '' HUP

export nnUNet_raw="/home/sun/Documents/DLBCL/autoPET/nnUNet_raw"
export nnUNet_preprocessed="/home/sun/Documents/DLBCL/autoPET/nnUNet_preprocessed"
export nnUNet_results="/home/sun/Documents/DLBCL/autoPET/nnUNet_results"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

TRAIN=/home/sun/miniconda3/envs/autopet/bin/nnUNetv2_train
PY=/home/sun/miniconda3/envs/autopet/bin/python
WEIGHTS=/home/sun/Documents/DLBCL/autoPET/Dataset222_AutoPETIII_2024/autoPET3_Trainer__nnUNetResEncUNetLPlansMultiTalent__3d_fullres_bs3
OUTROOT="$nnUNet_results/Dataset501_DLBCL_Lesion/autoPET3_Trainer_DLBCL_200ep_LR5e4__nnUNetResEncUNetLPlansMultiTalent__3d_fullres"
LOGDIR=/home/sun/Documents/DLBCL/logs/finetune_train

cd /home/sun/Documents/DLBCL

echo "driver start $(date --iso-8601=seconds) pid $$ ppid $PPID"

# -c 优先读 checkpoint_latest。best 比 latest 新（92 > 75），先盖过去再续训。
"$PY" - << 'PY'
import shutil
import torch
from pathlib import Path
fold = Path("/home/sun/Documents/DLBCL/autoPET/nnUNet_results/Dataset501_DLBCL_Lesion/autoPET3_Trainer_DLBCL_200ep_LR5e4__nnUNetResEncUNetLPlansMultiTalent__3d_fullres/fold_0")
best = torch.load(fold / "checkpoint_best.pth", map_location="cpu", weights_only=False)
latest_path = fold / "checkpoint_latest.pth"
latest_epoch = -1
if latest_path.is_file():
    latest = torch.load(latest_path, map_location="cpu", weights_only=False)
    latest_epoch = int(latest["current_epoch"])
best_epoch = int(best["current_epoch"])
print(f"best_epoch={best_epoch} latest_epoch={latest_epoch}", flush=True)
if best_epoch > latest_epoch:
    shutil.copy(fold / "checkpoint_best.pth", latest_path)
    print("copied checkpoint_best.pth over checkpoint_latest.pth", flush=True)
PY

echo "START_FOLD 0 resume $(date --iso-8601=seconds)"
"$TRAIN" 501 3d_fullres 0 \
  -tr autoPET3_Trainer_DLBCL_200ep_LR5e4 \
  -p nnUNetResEncUNetLPlansMultiTalent \
  --c --val_best
log=$(ls -t "$OUTROOT/fold_0"/training_log_*.txt | head -1)
grep -q "Training done." "$log"
grep -q "Validation complete" "$log"
echo "END_FOLD 0 $(date --iso-8601=seconds)"

for FOLD in 1 2 3 4; do
  echo "START_FOLD $FOLD $(date --iso-8601=seconds)"
  "$TRAIN" 501 3d_fullres "$FOLD" \
    -tr autoPET3_Trainer_DLBCL_200ep_LR5e4 \
    -p nnUNetResEncUNetLPlansMultiTalent \
    -pretrained_weights "$WEIGHTS/fold_${FOLD}/checkpoint_final.pth" \
    --val_best
  log=$(ls -t "$OUTROOT/fold_${FOLD}"/training_log_*.txt | head -1)
  grep -q "Training done." "$log"
  grep -q "Validation complete" "$log"
  echo "END_FOLD $FOLD $(date --iso-8601=seconds)"
done

OOF=/home/sun/Documents/DLBCL/autoPET/eval/oof_preds
rm -rf "$OOF"
mkdir -p "$OOF"
for FOLD in 0 1 2 3 4; do
  find "$OUTROOT/fold_${FOLD}/validation" -maxdepth 1 -name '*.nii.gz' -exec cp -n {} "$OOF/" \;
done
echo "oof files $(ls "$OOF"/*.nii.gz | wc -l)"

"$PY" /home/sun/Documents/DLBCL/scripts/finetune/evaluate_finetune.py \
  --labels "$nnUNet_raw/Dataset501_DLBCL_Lesion/labelsTr" \
  --predictions "$OOF" \
  --images "$nnUNet_raw/Dataset501_DLBCL_Lesion/imagesTr" \
  --out-csv /home/sun/Documents/DLBCL/autoPET/eval/finetune_oof_metrics.csv \
  --compare-csv /home/sun/Documents/DLBCL/autoPET/eval/zeroshot_metrics.csv \
  --out-json /home/sun/Documents/DLBCL/autoPET/eval/zeroshot_vs_finetune.json \
  --out-png /home/sun/Documents/DLBCL/autoPET/eval/finetune_bland_altman.png
echo "EVAL_DONE $(date --iso-8601=seconds)"
