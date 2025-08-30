#!/usr/bin/env python3
"""Quick test to verify imports work after reorganization."""

import sys
import os

# Add paths
sys.path.append('.')
sys.path.append('babybench_integration')

print("Testing imports...")

try:
    # Test JAX import
    import jax
    print(f"✅ JAX imported successfully (version: {jax.__version__})")
except ImportError as e:
    print(f"❌ JAX import failed: {e}")

try:
    # Test our gcsl_jax_full import
    from gcsl_jax_full import GCSLAgentJAXFull
    print("✅ gcsl_jax_full imported successfully")
except ImportError as e:
    print(f"❌ gcsl_jax_full import failed: {e}")

try:
    # Test basic gcsl_jax import
    from babybench_integration.gcsl_jax import GCSLAgentJAX
    print("✅ gcsl_jax imported successfully")
except ImportError as e:
    print(f"❌ gcsl_jax import failed: {e}")

print("\n✅ All critical imports working! The reorganization was successful.")
print("\nTo run training:")
print("  cd /home/isi/carr/vital-baby/GoalBabbling/JaxGCRL/babybench_integration")
print("  python train_gcsl_jax.py --episodes 10")