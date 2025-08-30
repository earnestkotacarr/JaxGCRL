# GoalBabbling Directory Structure

## 📁 Clean Organization

```
GoalBabbling/
├── JaxGCRL/                   # JAX implementations
│   ├── jaxgcrl/              # Original JaxGCRL source
│   └── babybench_integration/ # BabyBench-specific JAX code
│       ├── gcsl_jax.py       # Basic JAX GCSL (28.8 iter/s)
│       ├── gcsl_jax_full.py  # Fully optimized (38.1 steps/s)
│       ├── train_gcsl_jax.py # Original training script location
│       └── README.md         # JAX documentation
│
├── gcsl/                      # PyTorch/GCSL implementations
│   ├── GSCL/                 # Original GCSL source
│   └── babybench_integration/ # BabyBench-specific GCSL code
│       ├── gcsl_gpu.py       # PyTorch GPU implementation
│       ├── minimal_gcsl.py   # Reference implementation
│       ├── train_gcsl_gpu.py # PyTorch training script
│       └── README.md         # PyTorch documentation
│
├── train_gcsl_jax.py          # MAIN TRAINING SCRIPT (moved here for easy access) 🚀
├── run_training.sh            # Quick launcher script
├── HERE.md                    # Quick reference guide
│
├── results/                   # Training results
│   ├── jax/                  # JAX results
│   └── gcsl_gpu_*/           # Legacy results
│
├── runs/                      # Model checkpoints
│   ├── checkpoints_jax/      # JAX models (.pkl)
│   └── gcsl_gpu_*/           # Legacy runs
│
├── GCSL_Overnight_Experiment/ # Failed experiment (lessons learned)
├── Background/                # Reference materials
└── DIRECTORY_STRUCTURE.md     # This file
```

## 🚀 Quick Start

### JAX Training (Recommended)
```bash
cd /home/isi/carr/vital-baby/GoalBabbling
source ../venv_babybench/bin/activate
export MUJOCO_GL=osmesa
export JAX_PLATFORM_NAME=gpu

# Quick launch
bash run_training.sh 100

# Or direct execution
python train_gcsl_jax.py --episodes 100 --log_wandb
```

### PyTorch Training (Baseline)
```bash
cd /home/isi/carr/vital-baby/GoalBabbling/gcsl/babybench_integration
source ../../../venv_babybench/bin/activate
export MUJOCO_GL=osmesa

python train_gcsl_gpu.py --episodes 100 --checkpoint_every 10
```

## 📊 Output Locations

### Checkpoints
- **JAX Models**: `runs/checkpoints_jax/*.pkl`
- **PyTorch Models**: `runs/checkpoints_gpu/*.pt`

### Results
- **Training Metrics**: `results/jax/training_results_*.json`
- **W&B Logs**: https://wandb.ai/earnestkcarr-the-university-of-tokyo/vital-baby-gcsl-v2
- **Note**: W&B project renamed to `vital-baby-gcsl-v2` to fix permission issues

## 🎯 Key Files

### Main Training Files
- `train_gcsl_jax.py`: Main training script (in GoalBabbling root)
- `run_training.sh`: Quick launcher script
- `HERE.md`: Quick reference and instructions

### JAX Implementations (JaxGCRL/babybench_integration/)
- `gcsl_jax.py`: Basic JAX implementation (28.8 iter/s)
- `gcsl_jax_full.py`: Full optimization (38.1 steps/s)
- `train_gcsl_jax.py`: Original training script location

### PyTorch Implementations (gcsl/babybench_integration/)
- `gcsl_gpu.py`: PyTorch baseline (213 FPS)
- `minimal_gcsl.py`: Reference implementation
- `train_gcsl_gpu.py`: PyTorch training script

## 📈 Performance

| Implementation | Speed | Features |
|---------------|-------|----------|
| gcsl_jax.py | 28.8 iter/s | Basic JIT, simple buffer |
| gcsl_jax_full.py | 38.1 steps/s | All optimizations, scan loops |
| gcsl_gpu.py | 213 FPS | PyTorch baseline |

## 🔧 Configuration

### JAX Agent Parameters
```python
agent = GCSLAgentJAXFull(
    obs_dim=42049,        # BabyBench observation
    goal_dim=64,          # Goal representation
    action_dim=44,        # Self-touch DOF
    batch_size=256,
    gradient_steps_per_update=4,
    use_double_q=True,
    use_skip_connections=True,
    activation="gelu"
)
```

## 📝 Notes

- All new checkpoints go to `runs/checkpoints_*/`
- All results go to `results/*/`
- Legacy directories preserved for compatibility
- W&B integration configured and working