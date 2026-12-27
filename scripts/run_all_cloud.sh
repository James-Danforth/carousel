#!/usr/bin/env bash
# End-to-end RunPod trainer: runs Stage 1 (Pretraining) -> Stage 2 (RAG + Chat SFT) automatically.
# Usage (inside tmux on your RunPod pod):
#   bash scripts/run_all_cloud.sh /workspace/checkpoints/sanity_check/tokenizer.json 3000000000
set -euo pipefail

TOKENIZER="${1:-/workspace/checkpoints/carousel25m_stage1/tokenizer.json}"
TOKENS="${2:-3000000000}"
STAGE1_DIR="${3:-/workspace/checkpoints/carousel25m_stage1}"
STAGE2_DIR="${4:-/workspace/checkpoints/carousel25m_stage2_sft}"
RESUME_CKPT="${5:-}"

TRAIN_TOK_FLAG=""
if [ ! -f "$TOKENIZER" ]; then
    TRAIN_TOK_FLAG="--train-tokenizer"
fi

RESUME_FLAG=""
if [ -n "$RESUME_CKPT" ]; then
    RESUME_FLAG="--resume ${RESUME_CKPT}"
fi

echo "=== [1/2] Starting Stage 1 Pretraining (${TOKENS} tokens) -> ${STAGE1_DIR} ==="
python scripts/pretrain_cloud.py \
    ${TRAIN_TOK_FLAG} \
    ${RESUME_FLAG} \
    --tokenizer "${TOKENIZER}" \
    --d-model 512 --l1-slots 512 --l2-slots 64 --scratchpad-slots 32 \
    --eviction learned \
    --lr-muon 0.0003 --lr-adamw 1.5e-4 --weight-decay 0.05 \
    --tokens "${TOKENS}" \
    --seq-len 1024 --batch-size 16 --grad-accum 8 --grad-ckpt \
    --save-dir "${STAGE1_DIR}"

echo "=== [2/2] Stage 1 complete! Starting Stage 2 RAG + Chat SFT -> ${STAGE2_DIR} ==="
python scripts/sft_rag_cloud.py \
    --init-from "${STAGE1_DIR}/latest.pt" \
    --tokenizer "${TOKENIZER}" \
    --steps 4000 --batch-size 8 --grad-accum 4 \
    --save-dir "${STAGE2_DIR}"

echo "=== ALL DONE ==="
echo "Stage 1 base checkpoint: ${STAGE1_DIR}/latest.pt"
echo "Stage 2 SFT checkpoint:  ${STAGE2_DIR}/latest.pt"
echo "Tokenizer:               ${TOKENIZER}"
