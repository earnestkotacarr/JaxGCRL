"""
JAX-accelerated GCSL implementation for BabyBench.
Leverages JIT compilation and vectorization for massive speedups.
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad, random
import flax.linen as nn
from flax.training import train_state
import optax
import numpy as np
from typing import Dict, Tuple, Any, Optional
import logging
from functools import partial
import time

logger = logging.getLogger(__name__)


class GCSLNetwork(nn.Module):
    """Goal-conditioned policy network in JAX."""
    
    obs_dim: int
    goal_dim: int
    action_dim: int
    hidden_dims: Tuple[int, ...] = (512, 512, 256)
    
    @nn.compact
    def __call__(self, obs, goal):
        x = jnp.concatenate([obs, goal], axis=-1)
        for feat in self.hidden_dims:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)
            x = nn.LayerNorm()(x)
        
        action = nn.Dense(self.action_dim)(x)
        action = nn.tanh(action)
        value = nn.Dense(1)(x)
        
        return action, value


class ReplayBuffer:
    """Vectorized replay buffer for JAX."""
    
    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        goal_dim: int,
        action_dim: int
    ):
        self.capacity = capacity
        self.idx = 0
        self.size = 0
        
        # Pre-allocate arrays
        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.goals = np.zeros((capacity, goal_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
    
    def add(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool
    ):
        """Add transition to buffer."""
        self.observations[self.idx] = obs
        self.goals[self.idx] = goal
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_observations[self.idx] = next_obs
        self.dones[self.idx] = done
        
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int, key: jax.random.PRNGKey) -> Dict[str, jnp.ndarray]:
        """Sample batch of transitions."""
        indices = random.choice(key, self.size, shape=(batch_size,), replace=False)
        
        return {
            'observations': jnp.array(self.observations[indices]),
            'goals': jnp.array(self.goals[indices]),
            'actions': jnp.array(self.actions[indices]),
            'rewards': jnp.array(self.rewards[indices]),
            'next_observations': jnp.array(self.next_observations[indices]),
            'dones': jnp.array(self.dones[indices])
        }


class GCSLAgentJAX:
    """JAX-accelerated GCSL agent."""
    
    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (512, 512, 256),
        buffer_size: int = 100_000,
        batch_size: int = 256,
        learning_rate: float = 3e-4,
        seed: int = 0
    ):
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        
        # Initialize random key
        self.rng = random.PRNGKey(seed)
        
        # Create network
        self.network = GCSLNetwork(
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims
        )
        
        # Initialize parameters
        self.rng, init_rng = random.split(self.rng)
        dummy_obs = jnp.zeros((1, obs_dim))
        dummy_goal = jnp.zeros((1, goal_dim))
        params = self.network.init(init_rng, dummy_obs, dummy_goal)
        
        # Create optimizer and training state
        tx = optax.adam(learning_rate)
        self.state = train_state.TrainState.create(
            apply_fn=self.network.apply,
            params=params,
            tx=tx
        )
        
        # Create target network state
        self.target_state = train_state.TrainState.create(
            apply_fn=self.network.apply,
            params=params,
            tx=tx
        )
        
        # Replay buffer
        self.buffer = ReplayBuffer(buffer_size, obs_dim, goal_dim, action_dim)
        
        # JIT compile functions
        self.jit_train_step = jit(self._train_step)
        self.jit_get_action = jit(self._get_action)
        
        # Training stats
        self.training_steps = 0
        
        logger.info(f"JAX GCSL Agent initialized on {jax.devices()[0]}")
    
    def _get_action(
        self,
        params: Any,
        obs: jnp.ndarray,
        goal: jnp.ndarray,
        key: jax.random.PRNGKey,
        noise_scale: float = 0.1
    ) -> jnp.ndarray:
        """Get action from policy (JIT compiled)."""
        action, _ = self.network.apply(params, obs, goal)
        
        # Always add noise (scale can be 0 for no exploration)
        noise = random.normal(key, action.shape) * noise_scale
        action = action + noise
        action = jnp.clip(action, -1, 1)
        
        return action
    
    def select_action(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        explore: bool = True
    ) -> np.ndarray:
        """Select action using current policy."""
        self.rng, key = random.split(self.rng)
        
        obs_jnp = jnp.array(obs[np.newaxis, :])
        goal_jnp = jnp.array(goal[np.newaxis, :])
        
        noise_scale = 0.1 if explore else 0.0
        action = self.jit_get_action(
            self.state.params,
            obs_jnp,
            goal_jnp,
            key,
            noise_scale
        )
        
        return np.array(action[0])
    
    def _compute_loss(
        self,
        params: Any,
        target_params: Any,
        batch: Dict[str, jnp.ndarray]
    ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        """Compute GCSL loss."""
        # Forward pass
        predicted_actions, predicted_values = self.network.apply(
            params,
            batch['observations'],
            batch['goals']
        )
        
        # Policy loss - MSE between predicted and actual actions
        policy_loss = jnp.mean((predicted_actions - batch['actions']) ** 2)
        
        # Value loss - TD error
        _, next_values = self.network.apply(
            target_params,
            batch['next_observations'],
            batch['goals']
        )
        target_values = batch['rewards'] + 0.99 * next_values.squeeze() * (1 - batch['dones'])
        value_loss = jnp.mean((predicted_values.squeeze() - target_values) ** 2)
        
        # Total loss
        total_loss = policy_loss + 0.5 * value_loss
        
        metrics = {
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'total_loss': total_loss
        }
        
        return total_loss, metrics
    
    def _train_step(
        self,
        state: train_state.TrainState,
        target_state: train_state.TrainState,
        batch: Dict[str, jnp.ndarray]
    ) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """Single training step (JIT compiled)."""
        grad_fn = grad(self._compute_loss, has_aux=True)
        grads, metrics = grad_fn(state.params, target_state.params, batch)
        
        # Update parameters
        state = state.apply_gradients(grads=grads)
        
        return state, metrics
    
    def train_step(self) -> Dict[str, float]:
        """Train on a batch from replay buffer."""
        if self.buffer.size < self.batch_size:
            return {}
        
        # Sample batch
        self.rng, key = random.split(self.rng)
        batch = self.buffer.sample(self.batch_size, key)
        
        # Train step
        self.state, metrics = self.jit_train_step(
            self.state,
            self.target_state,
            batch
        )
        
        # Update target network
        if self.training_steps % 100 == 0:
            self.update_target_network(tau=0.005)
        
        self.training_steps += 1
        
        # Convert metrics to Python floats
        return {k: float(v) for k, v in metrics.items()}
    
    def update_target_network(self, tau: float = 0.005):
        """Soft update of target network."""
        new_target_params = jax.tree.map(
            lambda p, tp: tau * p + (1 - tau) * tp,
            self.state.params,
            self.target_state.params
        )
        self.target_state = self.target_state.replace(params=new_target_params)
    
    def save(self, path: str):
        """Save model parameters."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'params': self.state.params,
                'target_params': self.target_state.params,
                'training_steps': self.training_steps
            }, f)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model parameters."""
        import pickle
        with open(path, 'rb') as f:
            checkpoint = pickle.load(f)
        self.state = self.state.replace(params=checkpoint['params'])
        self.target_state = self.target_state.replace(params=checkpoint['target_params'])
        self.training_steps = checkpoint['training_steps']
        logger.info(f"Model loaded from {path}")


def benchmark_jax_vs_pytorch():
    """Benchmark JAX vs PyTorch performance."""
    import torch
    
    # Test dimensions
    obs_dim = 17439
    goal_dim = 64
    action_dim = 30
    batch_size = 256
    n_iterations = 100
    
    logger.info("=== JAX vs PyTorch Benchmark ===")
    logger.info(f"Observation dim: {obs_dim}")
    logger.info(f"Goal dim: {goal_dim}")
    logger.info(f"Batch size: {batch_size}")
    
    # JAX agent
    jax_agent = GCSLAgentJAX(
        obs_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        batch_size=batch_size
    )
    
    # Fill buffer with random data
    rng = np.random.RandomState(0)
    for _ in range(1000):
        obs = rng.randn(obs_dim).astype(np.float32)
        goal = rng.randn(goal_dim).astype(np.float32)
        action = rng.randn(action_dim).astype(np.float32)
        next_obs = rng.randn(obs_dim).astype(np.float32)
        jax_agent.buffer.add(obs, goal, action, 0.0, next_obs, False)
    
    # Warmup
    for _ in range(10):
        jax_agent.train_step()
    
    # Benchmark JAX
    start = time.time()
    for _ in range(n_iterations):
        metrics = jax_agent.train_step()
    jax_time = time.time() - start
    
    logger.info(f"\nJAX Performance:")
    logger.info(f"  Time for {n_iterations} iterations: {jax_time:.2f} seconds")
    logger.info(f"  Iterations/second: {n_iterations/jax_time:.1f}")
    logger.info(f"  Final loss: {metrics.get('total_loss', 0):.4f}")
    
    # Compare with PyTorch if available
    try:
        from gcsl_gpu import GCSLGPU
        
        # PyTorch agent
        torch_agent = GCSLGPU(
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            action_dim=action_dim,
            buffer_size=100_000,
            batch_size=batch_size,
            device='cuda:0'
        )
        
        # Fill buffer
        for _ in range(1000):
            obs = rng.randn(obs_dim).astype(np.float32)
            goal = rng.randn(goal_dim).astype(np.float32)
            action = rng.randn(action_dim).astype(np.float32)
            next_obs = rng.randn(obs_dim).astype(np.float32)
            torch_agent.buffer.add(obs, goal, action, 0.0, next_obs, False)
        
        # Warmup
        for _ in range(10):
            torch_agent.train_step()
        
        # Benchmark PyTorch
        start = time.time()
        for _ in range(n_iterations):
            metrics = torch_agent.train_step()
        pytorch_time = time.time() - start
        
        logger.info(f"\nPyTorch Performance:")
        logger.info(f"  Time for {n_iterations} iterations: {pytorch_time:.2f} seconds")
        logger.info(f"  Iterations/second: {n_iterations/pytorch_time:.1f}")
        
        logger.info(f"\n=== Results ===")
        logger.info(f"JAX Speedup: {pytorch_time/jax_time:.2f}x faster than PyTorch")
        
    except ImportError:
        logger.info("PyTorch comparison skipped (module not found)")
    
    return jax_time


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    logger.info("Testing JAX GCSL implementation...")
    logger.info(f"JAX devices: {jax.devices()}")
    
    # Run benchmark
    benchmark_jax_vs_pytorch()