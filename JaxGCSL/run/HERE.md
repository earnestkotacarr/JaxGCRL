# JAX GCSL Training - Run Directory

The JAX-accelerated GCSL training scripts have been organized into this dedicated run directory.

## 🚀 Quick Start

From this run directory:

```bash
cd /home/isi/carr/vital-baby/GoalBabbling/JaxGCRL/JaxGCSL/run
bash run_training.sh 100
```

Or directly:
```bash
python train_gcsl_jax.py --episodes 100
```

## 📁 File Locations

- **Training Script**: `train_gcsl_jax.py` (in this directory)
- **Launcher**: `run_training.sh` (in this directory)
- **JAX Implementation**: `../gcsl_jax_full.py` (parent directory)
- **Results**: `../../../results/jax/`
- **Checkpoints**: `../../../runs/checkpoints_jax/`

## 🔧 Configuration

The script automatically handles paths:
- BabyBench: `../../../../Babybench/BabyBench2025_Starter_Kit/`
- JaxGCRL implementation: `../` (parent directory)

## 📊 Training Options

```bash
# Quick test (5 episodes)
python train_gcsl_jax.py --episodes 5 --no_save

# Full training with W&B
python train_gcsl_jax.py --episodes 100 --log_wandb

# Training without saving checkpoints
python train_gcsl_jax.py --episodes 100 --no_save
```

## 🎯 Features

- JAX GPU acceleration (detecting both GPUs)
- 42K-dimensional observation handling
- Optimized with double-Q learning, skip connections
- ~38 steps/second performance
- Ready for vitality integration

## ⚡ Performance Notes

- First episode: ~1-2 minutes (JAX JIT compilation)
- Subsequent episodes: ~10-30 seconds each
- GPU utilization: Both CUDA devices detected

The training is now running from the GoalBabbling directory as requested!