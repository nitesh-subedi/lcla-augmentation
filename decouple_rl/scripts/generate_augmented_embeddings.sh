#!/bin/bash
# Generate augmented SigLIP-2 embeddings from rollout data
# This script generates 4x augmented versions per sample with different prompt variants

set -e  # Exit on error

# Configuration
DATA_DIR="/home/nitesh/IsaacSim5/IsaacLab/rollout_color/randomised_color"
OUTPUT_DIR="/home/nitesh/workspace/robotvlm/embeddings_output_augmented"
NUM_AUGMENTATIONS=4
MODEL_NAME="google/siglip2-base-patch16-224"
NUM_SAMPLES=0  # 0 = process all samples

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Augmented Embedding Generation"
echo "========================================"
echo "Data directory: $DATA_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Augmentations per sample: $NUM_AUGMENTATIONS"
echo "Model: $MODEL_NAME"
if [ "$NUM_SAMPLES" -gt 0 ]; then
    echo "Limiting to: $NUM_SAMPLES samples"
else
    echo "Processing: ALL samples"
fi
echo ""

# Run the embedding generation
python3 /home/nitesh/workspace/robotvlm/decouple_rl/scripts/test_siglip2_embeddings.py \
    --data_dir "$DATA_DIR" \
    --output_path "$OUTPUT_DIR" \
    --num_augmentations $NUM_AUGMENTATIONS \
    --num_samples $NUM_SAMPLES \
    --augment \
    --model_name "$MODEL_NAME" \
    --device cuda

echo ""
echo "========================================"
echo "Generation Complete!"
echo "========================================"
echo "Check output at: $OUTPUT_DIR"
