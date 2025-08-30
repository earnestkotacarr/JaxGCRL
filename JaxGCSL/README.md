# JAX-Accelerated GCSL for BabyBench

This directory contains the JAX-based GCSL implementation specifically optimized for BabyBench.

## 📁 Files

- `gcsl_jax.py` - Basic JAX GCSL implementation (28.8 iter/s)
- `gcsl_jax_full.py` - Fully optimized with all JaxGCRL features (38.1 steps/s)
- `train_gcsl_jax.py` - Training script for BabyBench integration

## 🚀 Quick Start

```bash
cd /home/isi/carr/vital-baby/GoalBabbling/JaxGCRL/babybench_integration
source ../../../venv_babybench/bin/activate
export MUJOCO_GL=osmesa

# Train with JAX
python train_gcsl_jax.py --episodes 100 --log_wandb
```

## 📊 Performance

- **Speed**: 38.1 effective steps/second (with 4x gradient steps)
- **GPU**: Optimized for NVIDIA RTX A6000
- **Memory**: Handles 42K-dimensional observations efficiently

## 🔧 Key Features

- ✅ JIT compilation with JAX
- ✅ lax.scan for multi-step updates  
- ✅ Gradient clipping and EMA
- ✅ Skip connections and layer norm
- ✅ Double Q-learning
- ✅ Vectorized replay buffer
- ✅ W&B integration

## 📈 W&B Tracking

Project: https://wandb.ai/earnestkcarr-the-university-of-tokyo/vital-baby-gcsl

## 💡 Usage Example

```python
from gcsl_jax_full import GCSLAgentJAXFull

agent = GCSLAgentJAXFull(
    obs_dim=42049,
    goal_dim=64,
    action_dim=44,
    batch_size=256,
    gradient_steps_per_update=4,
    use_double_q=True,
    use_skip_connections=True,
    activation="gelu"
)
```

## 📝 Documentation

- `README_JAX.md` - Detailed JAX implementation guide
- `JAX_OPTIMIZATION_COMPARISON.md` - Comparison with baseline
- `IMPLEMENTATION_STATUS.md` - Current development status