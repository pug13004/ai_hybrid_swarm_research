"""
Mathematical Foundations for FreeTierAutoMLLab_v5
Bayesian Decision Theory, Optimization Geometry, and Information Theory
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import math


@dataclass
class MDPState:
    """Markov Decision Process State for AutoML agent"""
    model_params: torch.Tensor
    dataset_info: Dict[str, Any]
    hardware_constraints: Dict[str, float]
    performance_metrics: Dict[str, float]
    resource_budget: float


@dataclass
class Action:
    """Action space for AutoML agent"""
    action_type: str  # 'train', 'prune', 'quantize', 'search_arch'
    parameters: Dict[str, Any]
    resource_cost: float


class BayesianPolicy(nn.Module):
    """Bayesian policy for agentic decision-making with Thompson sampling"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Policy network with uncertainty estimation
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # Mean and log variance
        )
        
        # Value network for baseline
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning action distribution and value"""
        # Policy parameters
        policy_out = self.policy_net(state)
        mean, log_var = torch.chunk(policy_out, 2, dim=-1)
        std = F.softplus(log_var) + 1e-6
        
        # Value
        value = self.value_net(state)
        
        return mean, std, value
    
    def sample_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Sample action using Thompson sampling"""
        mean, std, _ = self.forward(state)
        
        if deterministic:
            return torch.tanh(mean)
        else:
            # Thompson sampling: sample from posterior
            sampled_mean = mean + torch.randn_like(mean) * std
            return torch.tanh(sampled_mean)


class GVUOperator:
    """
    Generator-Verifier-Updater Operator for self-improvement
    Implements recursive flow ν_r parameterized by computational resource r
    """
    
    def __init__(self, generator, verifier, updater, resource_budget: float = 1.0):
        self.generator = generator
        self.verifier = verifier
        self.updater = updater
        self.resource_budget = resource_budget
        
    def __call__(self, current_params: torch.Tensor, state: MDPState) -> torch.Tensor:
        """Execute GVU loop: U ∘ V ∘ G"""
        
        # Allocate resources (simplified resource-aware scheduling)
        gen_resources = self.resource_budget * 0.5
        ver_resources = self.resource_budget * 0.3
        upd_resources = self.resource_budget * 0.2
        
        # Generator: Sample training traces/neural programs
        traces = self.generator.sample_traces(
            current_params, state, resource_budget=gen_resources
        )
        
        # Verifier: Score traces using internal reward models
        scored_traces = self.verifier.score_traces(
            traces, state, resource_budget=ver_resources
        )
        
        # Updater: Propose parameter updates based on scored traces
        updated_params = self.updater.update_params(
            current_params, scored_traces, resource_budget=upd_resources
        )
        
        return updated_params


class SharpnessAwareMinimizer:
    """
    Sharpness-Aware Minimization (SAM) with flat minima optimization
    Implements GC-WASAM: Gradient-Centralized Weight-Averaged SAM
    """
    
    def __init__(self, base_optimizer, rho: float = 0.05, adaptive: bool = True):
        self.base_optimizer = base_optimizer
        self.rho = rho
        self.adaptive = adaptive
        self.weight_averager = WeightAverager()
        
    @torch.no_grad()
    def compute_perturbation(self, model: nn.Module, loss_fn, data, target) -> Dict[str, torch.Tensor]:
        """Compute adversarial perturbation for SAM"""
        weights = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                weights[name] = param.detach().clone()
        
        # Enable gradient computation
        for param in model.parameters():
            if param.requires_grad:
                param.requires_grad = True
        
        # Forward pass
        output = model(data)
        loss = loss_fn(output, target)
        
        # Backward pass
        loss.backward()
        
        # Compute perturbation
        perturbations = {}
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                if self.adaptive:
                    # Adaptive perturbation based on parameter magnitude
                    grad_norm = param.grad.norm(2)
                    param_norm = param.norm(2)
                    scale = self.rho * param_norm / (grad_norm + 1e-12)
                    perturbations[name] = scale * param.grad
                else:
                    perturbations[name] = self.rho * param.grad / (param.grad.norm(2) + 1e-12)
        
        # Clear gradients
        self.base_optimizer.zero_grad()
        
        return perturbations
    
    def step(self, model: nn.Module, loss_fn, data, target):
        """SAM optimization step with weight averaging"""
        # Store current weights for averaging
        self.weight_averager.store_weights(model)
        
        # Compute perturbation
        perturbations = self.compute_perturbation(model, loss_fn, data, target)
        
        # Apply perturbation (two-step optimization)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in perturbations:
                    param.add_(perturbations[name])
        
        # Standard optimizer step on perturbed weights
        output = model(data)
        loss = loss_fn(output, target)
        loss.backward()
        self.base_optimizer.step()
        self.base_optimizer.zero_grad()
        
        # Restore original weights
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in perturbations:
                    param.sub_(perturbations[name])
        
        # Update weight average
        self.weight_averager.update_average(model)


class WeightAverager:
    """Stochastic Weight Averaging for flat minima"""
    
    def __init__(self, avg_start: float = 0.75, avg_freq: int = 1):
        self.avg_start = avg_start
        self.avg_freq = avg_freq
        self.step_count = 0
        self.averaged_weights = None
        self.n_averaged = 0
        
    def store_weights(self, model: nn.Module):
        """Store current model weights"""
        self.current_weights = {name: param.detach().clone() 
                               for name, param in model.named_parameters() 
                               if param.requires_grad}
    
    def update_average(self, model: nn.Module):
        """Update running average of weights"""
        self.step_count += 1
        
        if self.step_count >= self.avg_start * 1000:  # Assuming 1000 total steps
            if self.averaged_weights is None:
                self.averaged_weights = {name: param.detach().clone().float() 
                                       for name, param in model.named_parameters() 
                                       if param.requires_grad}
                self.n_averaged = 1
            else:
                # Exponential moving average
                decay = 0.9
                for name, param in model.named_parameters():
                    if param.requires_grad and name in self.averaged_weights:
                        self.averaged_weights[name] = (
                            decay * self.averaged_weights[name] + 
                            (1 - decay) * param.detach().float()
                        )
                self.n_averaged += 1
    
    def load_averaged_weights(self, model: nn.Module):
        """Load averaged weights into model"""
        if self.averaged_weights is not None:
            for name, param in model.named_parameters():
                if name in self.averaged_weights:
                    param.data.copy_(self.averaged_weights[name])


class InformationTheoreticLoss:
    """
    Information-theoretic objectives for representation learning
    Implements mutual information maximization and redundancy reduction
    """
    
    @staticmethod
    def barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor, lambda_param: float = 0.005) -> torch.Tensor:
        """Barlow Twins loss for redundancy reduction"""
        # Normalize representations
        z1_norm = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + 1e-6)
        z2_norm = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + 1e-6)
        
        # Cross-correlation matrix
        batch_size = z1.size(0)
        c = torch.mm(z1_norm.T, z2_norm) / batch_size
        
        # Loss function
        c_diff = (c - torch.eye(c.size(0), device=c.device)).pow(2)
        off_diagonal = c_diff.flatten()[1:].view(c.size(0) - 1, c.size(0) + 1)[:, 1:].flatten()
        
        loss = c_diff.diagonal().sum() + lambda_param * off_diagonal.sum()
        return loss
    
    @staticmethod
    def mutual_information_estimator(x: torch.Tensor, y: torch.Tensor, n_bins: int = 50) -> torch.Tensor:
        """Estimate mutual information using histogram-based method"""
        # Discretize continuous variables
        x_bins = torch.histc(x, bins=n_bins, min=x.min(), max=x.max())
        y_bins = torch.histc(y, bins=n_bins, min=y.min(), max=y.max())
        
        # Joint histogram
        joint_2d = torch.histogram2d(x.flatten(), y.flatten(), bins=n_bins)[0]
        
        # Normalize to get probabilities
        p_x = x_bins / x_bins.sum()
        p_y = y_bins / y_bins.sum()
        p_xy = joint_2d / joint_2d.sum()
        
        # Calculate mutual information
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                    mi += p_xy[i, j] * torch.log(p_xy[i, j] / (p_x[i] * p_y[j]))
        
        return mi


class ResourceAwareReward:
    """
    Resource-aware reward shaping for FLOPs-penalized optimization
    """
    
    @staticmethod
    def compute_reward(accuracy: float, flops: float, max_flops: float, 
                      alpha: float = 0.9) -> float:
        """Compute reward with multiplicative FLOPs penalty"""
        # Accuracy reward
        accuracy_reward = accuracy
        
        # FLOPs penalty (normalized to [0, 1])
        flops_penalty = max(0, 1 - (flops / max_flops))
        
        # Combined reward with weighting
        combined_reward = accuracy_reward * (alpha + (1 - alpha) * flops_penalty)
        
        return combined_reward


class MetaOptimizer:
    """
    Meta-optimization for AutoML agent evolution
    Implements gradient-based meta-learning for hyperparameter optimization
    """
    
    def __init__(self, meta_lr: float = 1e-3):
        self.meta_lr = meta_lr
        
    def meta_update(self, model: nn.Module, meta_loss: torch.Tensor):
        """Perform meta-gradient update"""
        meta_grads = torch.autograd.grad(meta_loss, model.parameters(), 
                                       create_graph=True, retain_graph=True)
        
        with torch.no_grad():
            for param, meta_grad in zip(model.parameters(), meta_grads):
                if meta_grad is not None:
                    param.data.add_(-self.meta_lr, meta_grad)


# Utility functions for optimization geometry
def compute_hessian_eigenvalues(model: nn.Module, loss_fn, data, target, 
                              n_power_iter: int = 10) -> torch.Tensor:
    """Compute top eigenvalues of Hessian for landscape analysis"""
    # Flatten parameters
    params = torch.cat([p.flatten() for p in model.parameters() if p.requires_grad])
    
    # Compute gradient
    output = model(data)
    loss = loss_fn(output, target)
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
    grad_vector = torch.cat([g.flatten() for g in grads])
    
    # Power iteration for top eigenvalue
    v = torch.randn_like(grad_vector)
    v = v / v.norm()
    hv_vector = None
    
    for _ in range(n_power_iter):
        # Hessian-vector product
        hv = torch.autograd.grad(grad_vector, model.parameters(), 
                               grad_outputs=v, retain_graph=True)
        hv_vector = torch.cat([h.flatten() for h in hv])
        
        v = hv_vector / hv_vector.norm()
    
    # Rayleigh quotient
    lambda_max = torch.dot(v, hv_vector) if hv_vector is not None else torch.tensor(0.0)
    
    return lambda_max


def compute_sharpness(model: nn.Module, loss_fn, data, target, epsilon: float = 1e-3) -> float:
    """Compute local sharpness around current parameters"""
    original_loss = loss_fn(model(data), target)
    
    # Random perturbation
    noise_dict = {}
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                noise = torch.randn_like(param) * epsilon
                noise_dict[param] = noise
                param.add_(noise)
    
    perturbed_loss = loss_fn(model(data), target)
    
    # Restore original parameters
    with torch.no_grad():
        for param, noise in noise_dict.items():
            param.sub_(noise)
    
    sharpness = abs(perturbed_loss - original_loss)
    return sharpness.item()