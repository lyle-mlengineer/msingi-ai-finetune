#!/usr/bin/env bash
# One-command T4 fine-tune. Run from the repository root after preparing data.
#
#   bash scripts/finetune_t4.sh
#   BATCH=800 ACCUM=3 EPOCHS=20 bash scripts/finetune_t4.sh
#
# Everything below can be overridden with environment variables, so the same
# script works on a Colab T4, a local 16 GB card and a rented A10.
set -euo pipefail

F5_DIR="${F5_DIR:-F5-TTS}"
DATASET="${DATASET:-kenyan_voices_char}"
PRETRAIN="${PRETRAIN:-ckpts/sauti/model_last.pt}"
EXP="${EXP:-F5TTS_v1_Base}"
LR="${LR:-1e-5}"
BATCH="${BATCH:-1200}"          # mel frames per GPU per step
ACCUM="${ACCUM:-2}"             # gradient accumulation
EPOCHS="${EPOCHS:-30}"
WARMUP="${WARMUP:-60}"
MAX_SAMPLES="${MAX_SAMPLES:-32}"
SAVE_EVERY="${SAVE_EVERY:-25}"
LAST_EVERY="${LAST_EVERY:-100}"
KEEP="${KEEP:-4}"
PRECISION="${PRECISION:-fp16}"  # T4 has no bf16 -> fp16
BNB="${BNB:-0}"                 # 1 enables 8-bit Adam (saves ~2 GB)

die() { echo "error: $*" >&2; exit 1; }

[ -d "$F5_DIR" ] || die "F5-TTS not found at $F5_DIR - git clone https://github.com/SWivid/F5-TTS.git"
[ -d "$F5_DIR/data/$DATASET" ] || die "dataset not prepared at $F5_DIR/data/$DATASET (see README step 2)"
[ -f "$PRETRAIN" ] || die "pretrained checkpoint not found at $PRETRAIN"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU:"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "T4" && [ "$PRECISION" = "bf16" ]; then
    die "this GPU is a T4: bf16 is unsupported, set PRECISION=fp16"
  fi
else
  echo "warning: nvidia-smi not found - training on CPU will take days"
fi

EXTRA=()
[ "$BNB" = "1" ] && EXTRA+=(--bnb_optimizer)

echo
echo "exp=$EXP dataset=$DATASET lr=$LR frames=$BATCH accum=$ACCUM epochs=$EPOCHS precision=$PRECISION"
echo

cd "$F5_DIR"
exec accelerate launch --mixed_precision="$PRECISION" \
  src/f5_tts/train/finetune_cli.py \
  --exp_name "$EXP" \
  --dataset_name "$DATASET" \
  --tokenizer char \
  --pretrain "../$PRETRAIN" \
  --finetune \
  --learning_rate "$LR" \
  --batch_size_per_gpu "$BATCH" \
  --batch_size_type frame \
  --max_samples "$MAX_SAMPLES" \
  --grad_accumulation_steps "$ACCUM" \
  --epochs "$EPOCHS" \
  --num_warmup_updates "$WARMUP" \
  --save_per_updates "$SAVE_EVERY" \
  --last_per_updates "$LAST_EVERY" \
  --keep_last_n_checkpoints "$KEEP" \
  --max_grad_norm 1.0 \
  "${EXTRA[@]}" \
  --log_samples
