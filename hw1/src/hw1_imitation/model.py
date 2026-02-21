"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        layers = []
        curr_dim = state_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, dim))
            layers.append(nn.ReLU())
            curr_dim = dim
        layers.append(nn.Linear(curr_dim, action_dim * chunk_size))
        self.net = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        # Predict the action chunk (flattened)
        pred_flat = self.net(state)
        # Reshape to (batch, chunk_size, action_dim)
        pred = pred_flat.view(-1, self.chunk_size, self.action_dim)
        # Compute MSE loss
        return nn.functional.mse_loss(pred, action_chunk)

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        # Predict the action chunk (flattened)
        pred_flat = self.net(state)
        # Reshape to (batch, chunk_size, action_dim)
        return pred_flat.view(-1, self.chunk_size, self.action_dim)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        
        # Network takes (state, action_chunk, t) as input
        # Flattened input dim: state_dim + action_dim * chunk_size + 1
        input_dim = state_dim + action_dim * chunk_size + 1
        
        layers = []
        curr_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, dim))
            layers.append(nn.ReLU())
            curr_dim = dim
        layers.append(nn.Linear(curr_dim, action_dim * chunk_size))
        self.net = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        # Sample time t uniformly from [0, 1]
        t = torch.rand(action_chunk.shape[0], device=action_chunk.device)
        
        # Sample noise x_1 from standard normal
        x_1 = torch.randn_like(action_chunk)
        
        # Target action chunk is x_0
        x_0 = action_chunk
        
        # Linear property of Flow Matching: x_t = (1 - t) * x_0 + t * x_1
        # Use simple broadcasting for t
        t_view = t.view(-1, 1, 1)
        x_t = (1 - t_view) * x_0 + t_view * x_1
        
        # The target vector field is u_t = x_1 - x_0
        target_v = x_1 - x_0
        
        # Flatten input for the network: (state, x_t_flat, t)
        state_flat = state
        x_t_flat = x_t.view(x_t.shape[0], -1)
        t_in = t.view(-1, 1)
        
        net_input = torch.cat([state_flat, x_t_flat, t_in], dim=-1)
        
        # Predict vector field
        v_pred_flat = self.net(net_input)
        
        # Reshape to match action_chunk shape
        v_pred = v_pred_flat.view_as(action_chunk)
        
        # MSE loss between predicted velocity and target velocity
        return nn.functional.mse_loss(v_pred, target_v)

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        # Initial sample x_0 ~ N(0, I) (wait, usually we generate FROM noise TO data)
        # In this formulation x_t = (1-t)x_0 + t x_1. 
        # t=0 is data (x_0), t=1 is noise (x_1).
        # So we start at t=1 (noise) and solve ODE backward to t=0? 
        # Or standard generation: start at noise (t=0 or t=1 depending on definition).
        # Let's align with the loss definition:
        # Loss uses x_t = (1-t)x_0 + t x_1.
        # t=0 -> x_0 (Data). t=1 -> x_1 (Noise).
        # So during inference, we start from Noise (t=1) and go to Data (t=0).
        # Integration direction is dt = -1.
        # dx/dt = v(x, t).
        # We use Euler method: x_{t - dt} = x_t - v(x_t, t) * dt
        
        batch_size = state.shape[0]
        device = state.device
        
        # Start from noise (t=1)
        x_current = torch.randn(batch_size, self.chunk_size, self.action_dim, device=device)
        
        # Time steps from 1.0 down to 0.0
        times = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        dt = 1.0 / num_steps
        
        for i in range(num_steps):
            t_curr = times[i]
            
            # Prepare network input
            x_flat = x_current.view(batch_size, -1)
            t_in = torch.full((batch_size, 1), t_curr.item(), device=device)
            net_input = torch.cat([state, x_flat, t_in], dim=-1)
            
            # Predict velocity
            v_pred_flat = self.net(net_input)
            v_pred = v_pred_flat.view(batch_size, self.chunk_size, self.action_dim)
            
            # Euler step: x_{new} = x_{old} + v * (-dt) = x_{old} - v * dt
            # Note: We are going from t=1 to t=0, so delta_t is negative
            x_current = x_current - v_pred * dt
            
        return x_current


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
