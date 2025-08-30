# Goal Babbling Experiments - JAX Accelerated

## 🚀 Current Status: JAX Implementation Complete!

### Recent Success (August 27, 2025)
- **JAX GCSL implementation** achieving 38.1 steps/second
- **GPU acceleration** with 2x RTX A6000
- **Training scripts** ready and tested
- **W&B integration** fixed (project: vital-baby-gcsl-v2)

## Directory Structure

```
JaxGCRL/JaxGCSL/
├── run/                                # THIS DIRECTORY - Training environment 🚀
│   ├── train_gcsl_jax.py              # Main training script
│   ├── run_training.sh                # Quick launcher
│   ├── README.md                      # This file
│   ├── HERE.md                        # Quick reference
│   ├── plan.md                        # Training plan
│   └── DIRECTORY_STRUCTURE.md        # Detailed structure
├── gcsl_jax_full.py                   # Optimized JAX implementation (38.1 steps/s)
├── gcsl_jax.py                        # Basic JAX implementation (28.8 iter/s)
└── (parent directories)
    ├── results/jax/                   # Training outputs
    └── runs/checkpoints_jax/          # Model checkpoints
```

## Performance Metrics

| Implementation | Speed | Status | Hardware |
|---------------|-------|---------|----------|
| JAX Full (Optimized) | 38.1 steps/s | ✅ Working | 2x RTX A6000 |
| JAX Basic | 28.8 iter/s | ✅ Working | GPU |
| PyTorch Baseline | 213 FPS | ✅ Working | GPU |
| Original GCSL | Failed | ❌ Lessons learned | CPU |

## Lessons Learned

### From Failed GCSL Experiment (Aug 26-27, 2024)
- **Critical Flaw**: Used first 50 dims of 17,439-dim observation as goals
- **Result**: Vitality collapsed from 0.137 to 0.000
- **Key Lesson**: Goal representation matters more than the algorithm

### From JAX Implementation (Aug 27, 2025)
- **Success**: Full GPU utilization with JAX JIT compilation
- **Optimization**: 4 gradient steps per update for efficiency
- **Scale**: Handles 42,049-dimensional observations smoothly

## Next Steps

1. Run full-scale training (100-1000 episodes)
2. Add vitality-guided goal selection mechanism
3. Design task-aligned goal representations using touch patterns
4. Implement VAE for dimensionality reduction

## Quick Start

### Run JAX Training (Recommended)
```bash
cd /home/isi/carr/vital-baby/GoalBabbling/JaxGCRL/JaxGCSL/run
source ../../../../venv_babybench/bin/activate
bash run_training.sh 100  # Train for 100 episodes
```

### Run with W&B Logging
```bash
python train_gcsl_jax.py --episodes 100 --log_wandb
```

### Run without saving checkpoints (for testing)
```bash
python train_gcsl_jax.py --episodes 10 --no_save
```

## Dependencies

- BabyBench environment
- JAX, jaxlib, Flax, Optax (for JAX implementation)
- PyTorch (for baseline comparisons)
- NumPy
- Weights & Biases (for logging)
- MuJoCo with headless rendering (MUJOCO_GL=osmesa)

## Citation

If using this code, please reference the vitality metric from:
- Computing Vitality paper (in Background/)
- BabyBench 2025 competition