#!/bin/bash
#
# JAX-accelerated GCSL training launcher
# Run from JaxGCRL/JaxGCSL/run directory
#

echo "=========================================="
echo "JAX-ACCELERATED GCSL TRAINING"  
echo "=========================================="

# Activate virtual environment (updated path for new location)
source ../../../../venv_babybench/bin/activate

# Set up environment
export MUJOCO_GL=osmesa
export JAX_PLATFORM_NAME=gpu

# Default settings
EPISODES=${1:-100}
WANDB_FLAG=""

# Check if W&B logging requested
if [ "$2" == "wandb" ]; then
    WANDB_FLAG="--log_wandb"
    echo "📊 W&B logging enabled"
fi

echo "📦 Episodes: $EPISODES"
echo "📍 Running from: $(pwd)"
echo "🚀 Starting training..."
echo ""

# Run training
python train_gcsl_jax.py --episodes $EPISODES $WANDB_FLAG

echo ""
echo "✅ Training complete!"