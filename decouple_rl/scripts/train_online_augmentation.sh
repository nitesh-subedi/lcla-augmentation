#!/bin/bash

# Online Augmentation Training with CLIP
# Fast iteration - no need to pre-generate embeddings!

OUTPUT_DIR="${1:-decouple_rl/adapters/clip_online_aug}"
EPOCHS="${2:-100}"
BATCH_SIZE="${3:-256}"
LR="${4:-3e-4}"

# Teacher component
A_PRIV_PATH="decouple_rl/adapters/a_priv_from_new_model.pt"
FROZEN_ACTION_HEAD="decouple_rl/adapters/action_head_from_new_model.pt"

# Data path
PT_DIRS="/home/spark1/vla_workspace/robotvlm/rollouts_50k_randomised"

mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo "Online Augmentation Training (CLIP)"
echo "============================================"
echo ""
echo "Configuration:"
echo "  Model: SMALLER (256 hidden, 3 layers)"
echo "  Regularization: STRONG (dropout 0.3, wd 1e-3)"
echo "  Augmentation: ON-THE-FLY (aggressive)"
echo "  Embedding: CLIP (real-time generation)"
echo "  Action Loss: ENABLED (Weight=1.0)"
echo "  Learning Rate: ${LR}"
echo ""

./venv/bin/python decouple_rl/training/4_train_with_online_augmentation.py \
    --priv_adapter_path "${A_PRIV_PATH}" \
    --frozen_action_head "${FROZEN_ACTION_HEAD}" \
    --data_dir "${PT_DIRS}" \
    --output_dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --hidden_dim 256 \
    --num_layers 3 \
    --dropout 0.3 \
    --weight_decay 1e-3 \
    --lam_recon 1.0 \
    --lam_cycle 1.0 \
    --lam_action 5.0 \
    --augment

echo ""
echo "Training Complete!"
echo "Best checkpoint: ${OUTPUT_DIR}/adapter.clip_online.z256_best.pt"
