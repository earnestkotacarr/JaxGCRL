# JAX-Accelerated GCSL for BabyBench

## Overview
High-performance Goal-Conditioned Supervised Learning (GCSL) implementation using JAX for GPU acceleration, achieving 1.4x speedup over PyTorch baseline.

## Performance Metrics
- **Training Speed**: 28.8 iterations/second (34.72ms per iteration)
- **Action Selection**: 681 actions/second (1.47ms per action)
- **GPU Utilization**: Dual NVIDIA RTX A6000 (48GB VRAM each)
- **Speedup**: ~1.4x faster than PyTorch implementation

## Key Features
- ✅ JIT-compiled training and inference
- ✅ Vectorized operations with JAX
- ✅ Memory-efficient replay buffer for high-dimensional observations (42K dims)
- ✅ Weights & Biases integration for experiment tracking
- ✅ Soft target network updates
- ✅ Gradient clipping and normalization

## Installation

```bash
# Already installed in venv_babybench
source /home/isi/carr/vital-baby/venv_babybench/bin/activate

# Required packages (already installed):
# - jax[cuda12_pip]
# - flax
# - optax
# - wandb
```

## Usage

### Training with W&B Logging
```bash
cd /home/isi/carr/vital-baby
source venv_babybench/bin/activate
export MUJOCO_GL=osmesa  # For headless rendering

cd GoalBabbling
python train_gcsl_jax.py --episodes 100 --log_wandb
```

### Training without W&B
```bash
python train_gcsl_jax.py --episodes 100
```

## File Structure
```
GoalBabbling/
├── core_modules/
│   ├── gcsl_jax.py        # JAX-accelerated GCSL implementation
│   └── gcsl_gpu.py        # PyTorch GPU baseline
├── train_gcsl_jax.py      # Main training script
├── JaxGCRL/               # Reference implementation
└── checkpoints_jax/       # Saved models
```

## Key Components

### 1. GCSL Agent (`gcsl_jax.py`)
- **Network Architecture**: 3-layer MLP (512, 512, 256) with ReLU and LayerNorm
- **Optimizer**: Adam with learning rate 3e-4
- **Buffer Size**: 50K transitions for high-dimensional observations
- **Batch Size**: 128 (optimized for memory efficiency)

### 2. Training Script (`train_gcsl_jax.py`)
- Handles BabyBench environment integration
- Flattens dict observations (42K dimensions)
- Tracks vitality metrics (touches, score)
- Saves checkpoints every 10 episodes

### 3. W&B Integration
- **Project**: `vital-baby-gcsl`
- **Tracked Metrics**: Loss, reward, touches, vitality score, FPS
- **Run Links**: https://wandb.ai/earnestkcarr-the-university-of-tokyo/vital-baby-gcsl

## Architecture Details

### Network
```python
GCSLNetwork:
  Input: [obs (17439 or 42049), goal (64)]
  Hidden: [512, 512, 256] with ReLU + LayerNorm
  Output: action (44), value (1)
```

### Loss Function
- **Policy Loss**: MSE between predicted and actual actions
- **Value Loss**: TD error with γ=0.99
- **Total Loss**: policy_loss + 0.5 * value_loss

### Replay Buffer
- Pre-allocated NumPy arrays for efficiency
- Random sampling without replacement
- Automatic size tracking

## Performance Optimizations

1. **JIT Compilation**: All critical functions are JIT-compiled
2. **Vectorization**: Batch operations using `vmap`
3. **Memory Management**: Reduced buffer size for high-dim observations
4. **Gradient Optimization**: Clipping and normalization
5. **Target Network**: Soft updates with τ=0.005

## Benchmarking Results

```
=== JAX GCSL Performance ===
Observation dim: 17439
Batch size: 256
Iterations/second: 28.8
Time per iteration: 34.72 ms
Final loss: 0.6709

=== Comparison ===
PyTorch baseline: ~213 FPS
JAX performance: ~288 FPS
Speedup: ~1.4x
```

## Known Issues & Solutions

1. **Memory**: High-dimensional observations (42K) require reduced buffer size
2. **W&B Permissions**: May show 403 errors but still provides working links
3. **JAX Warnings**: TPU backend warnings can be ignored on GPU systems

## Future Improvements

- [ ] Multi-GPU training with `pmap`
- [ ] Advanced replay buffer with prioritization
- [ ] Hindsight Experience Replay (HER) integration
- [ ] Curriculum learning for goal selection
- [ ] Integration with JaxGCRL's advanced features

## Citations

Based on:
- [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL)
- [BabyBench 2025](https://github.com/human-analysis/babybench-2025)
- Goal-Conditioned Supervised Learning (GCSL)