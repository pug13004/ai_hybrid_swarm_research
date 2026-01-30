"""
GC-WASAM: Gradient-Centralized Weight-Averaged SAM
Advanced optimization for flat minima under low-precision constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import math
from collections import defaultdict

from mathematical_foundations import SharpnessAwareMinimizer, WeightAverager, compute_sharpness


@dataclass
class OptimizationState:
    """State for tracking optimization progress"""
    step: int
    loss: float
    accuracy: float
    gradient_norm: float
    sharpness: float
    weight_norm: float
    learning_rate: float
    momentum_norm: float


class GradientCentralizer:
    """
    Centralizes gradients to stabilize perturbation direction
    Critical for low-precision (AMP) training
    """
    
    def __init__(self, centralization_strength: float = 0.9):
        self.centralization_strength = centralization_strength
        
    def centralize_gradients(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Centralize gradients across all parameters"""
        grad_norms = {}
        
        # Group gradients by layer type
        conv_grads = []
        linear_grads = []
        bn_grads = []
        
        for name, param in model.named_parameters():
            if param.grad is not None and param.requires_grad:
                grad_flat = param.grad.flatten()
                
                if 'conv' in name.lower():
                    conv_grads.append(grad_flat)
                elif 'linear' in name.lower() or 'fc' in name.lower():
                    linear_grads.append(grad_flat)
                elif 'bn' in name.lower() or 'batchnorm' in name.lower():
                    bn_grads.append(grad_flat)
                else:
                    linear_grads.append(grad_flat)  # Default to linear
        
        # Centralize each group
        all_grads = []
        
        if conv_grads:
            conv_flat = torch.cat(conv_grads)
            conv_mean = conv_flat.mean()
            conv_centralized = []
            for grad in conv_grads:
                centralized = grad - conv_mean * self.centralization_strength
                conv_centralized.append(centralized)
            all_grads.extend(conv_centralized)
            grad_norms['conv'] = torch.cat(conv_centralized).norm().item()
        
        if linear_grads:
            linear_flat = torch.cat(linear_grads)
            linear_mean = linear_flat.mean()
            linear_centralized = []
            for grad in linear_grads:
                centralized = grad - linear_mean * self.centralization_strength
                linear_centralized.append(centralized)
            all_grads.extend(linear_centralized)
            grad_norms['linear'] = torch.cat(linear_centralized).norm().item()
        
        if bn_grads:
            bn_flat = torch.cat(bn_grads)
            bn_mean = bn_flat.mean()
            bn_centralized = []
            for grad in bn_grads:
                centralized = grad - bn_mean * self.centralization_strength
                bn_centralized.append(centralized)
            all_grads.extend(bn_centralized)
            grad_norms['batchnorm'] = torch.cat(bn_centralized).norm().item()
        
        # Apply centralized gradients back to model
        idx = 0
        for name, param in model.named_parameters():
            if param.grad is not None and param.requires_grad:
                param_size = param.grad.numel()
                param.grad.copy_(all_grads[idx].reshape(param.grad.shape))
                idx += 1
        
        return grad_norms


class AdaptivePerturbationScale:
    """
    Adaptive perturbation scaling for SAM
    Adjusts rho based on loss landscape and training phase
    """
    
    def __init__(self, initial_rho: float = 0.05, min_rho: float = 0.01, max_rho: float = 0.2):
        self.initial_rho = initial_rho
        self.min_rho = min_rho
        self.max_rho = max_rho
        self.loss_history = []
        self.sharpness_history = []
        
    def compute_adaptive_rho(self, current_loss: float, current_sharpness: float, 
                           step: int, max_steps: int) -> float:
        """Compute adaptive perturbation scale"""
        # Track history
        self.loss_history.append(current_loss)
        self.sharpness_history.append(current_sharpness)
        
        # Keep only recent history
        window_size = min(50, len(self.loss_history))
        if len(self.loss_history) > window_size:
            self.loss_history = self.loss_history[-window_size:]
            self.sharpness_history = self.sharpness_history[-window_size:]
        
        # Compute trends
        if len(self.loss_history) >= 10:
            loss_trend = np.polyfit(range(len(self.loss_history)), self.loss_history, 1)[0]
            sharpness_trend = np.polyfit(range(len(self.sharpness_history)), self.sharpness_history, 1)[0]
        else:
            loss_trend = 0
            sharpness_trend = 0
        
        # Base scaling based on training progress
        progress_factor = 1.0 - (step / max_steps)  # Decrease over time
        
        # Adjust based on loss landscape
        if loss_trend > 0:  # Loss increasing
            rho_factor = 1.5  # Increase perturbation
        elif sharpness_trend > 0:  # Sharpness increasing
            rho_factor = 1.2  # Slightly increase perturbation
        else:
            rho_factor = 1.0  # Maintain current scale
        
        # Compute adaptive rho
        adaptive_rho = self.initial_rho * progress_factor * rho_factor
        
        # Clamp to valid range
        return max(self.min_rho, min(self.max_rho, adaptive_rho))


class CentralizedSAM(SharpnessAwareMinimizer):
    """
    Gradient-Centralized Sharpness-Aware Minimization
    Combines gradient centralization with SAM for better stability
    """
    
    def __init__(self, base_optimizer, rho: float = 0.05, adaptive: bool = True,
                 centralization_strength: float = 0.9):
        super().__init__(base_optimizer, rho, adaptive)
        self.centralizer = GradientCentralizer(centralization_strength)
        self.adaptive_scaler = AdaptivePerturbationScale(rho) if adaptive else None
        self.optimization_history = []
        
    def step(self, model: nn.Module, loss_fn, data, target, step: int = 0, max_steps: int = 1000):
        """Enhanced SAM step with gradient centralization"""
        
        # Store current weights
        self.weight_averager.store_weights(model)
        
        # Forward pass for current weights
        with torch.no_grad():
            current_loss = loss_fn(model(data), target).item()
        
        # Compute sharpness for adaptive scaling
        with torch.no_grad():
            current_sharpness = compute_sharpness(model, loss_fn, data, target, epsilon=1e-4)
        
        # Compute adaptive rho if enabled
        if self.adaptive_scaler is not None:
            adaptive_rho = self.adaptive_scaler.compute_adaptive_rho(
                current_loss, current_sharpness, step, max_steps
            )
            self.rho = adaptive_rho
        
        # Standard forward pass for gradient computation
        output = model(data)
        loss = loss_fn(output, target)
        
        # Backward pass
        loss.backward()
        
        # Centralize gradients
        grad_norms = self.centralizer.centralize_gradients(model)
        
        # Compute perturbation with centralized gradients
        perturbations = {}
        total_grad_norm = 0.0
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                # Adaptive perturbation based on parameter magnitude and gradient
                param_norm = param.norm(2)
                grad_norm = param.grad.norm(2)
                
                if self.adaptive:
                    # Enhanced adaptive scaling
                    scale = self.rho * param_norm / (grad_norm + 1e-12)
                    # Additional scaling based on layer type
                    if 'conv' in name.lower():
                        scale *= 1.2  # Larger for conv layers
                    elif 'bn' in name.lower():
                        scale *= 0.5  # Smaller for batchnorm
                else:
                    scale = self.rho * param.norm(2) / (param.grad.norm(2) + 1e-12)
                
                perturbations[name] = scale * param.grad
                total_grad_norm += grad_norm.item() ** 2
        
        total_grad_norm = math.sqrt(total_grad_norm)
        
        # Apply perturbation
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in perturbations:
                    param.add_(perturbations[name])
        
        # Clear gradients and recompute on perturbed weights
        self.base_optimizer.zero_grad()
        
        # Second forward pass on perturbed weights
        output_perturbed = model(data)
        loss_perturbed = loss_fn(output_perturbed, target)
        loss_perturbed.backward()
        
        # Apply optimizer step
        self.base_optimizer.step()
        self.base_optimizer.zero_grad()
        
        # Restore original weights
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in perturbations:
                    param.sub_(perturbations[name])
        
        # Update weight average
        self.weight_averager.update_average(model)
        
        # Track optimization state
        with torch.no_grad():
            weight_norm = sum(p.norm(2).item() ** 2 for p in model.parameters() if p.requires_grad)
            weight_norm = math.sqrt(weight_norm)
        
        optimization_state = OptimizationState(
            step=step,
            loss=current_loss,
            accuracy=output.argmax(dim=1).eq(target).float().mean().item(),
            gradient_norm=total_grad_norm,
            sharpness=current_sharpness,
            weight_norm=weight_norm,
            learning_rate=self.base_optimizer.param_groups[0]['lr'],
            momentum_norm=self._compute_momentum_norm()
        )
        
        self.optimization_history.append(optimization_state)
        
        return optimization_state
    
    def _compute_momentum_norm(self) -> float:
        """Compute norm of momentum buffers"""
        total_momentum = 0.0
        for group in self.base_optimizer.param_groups:
            for p in group['params']:
                if p in self.base_optimizer.state:
                    state = self.base_optimizer.state[p]
                    if 'momentum_buffer' in state:
                        momentum = state['momentum_buffer']
                        total_momentum += momentum.norm(2).item() ** 2
        return math.sqrt(total_momentum)


class GCWASAM:
    """
    Gradient-Centralized Weight-Averaged SAM (GC-WASAM)
    The complete unified protocol for flat minima optimization
    """
    
    def __init__(self, model: nn.Module, base_optimizer_class=torch.optim.AdamW,
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4,
                 rho: float = 0.05, adaptive: bool = True,
                 swa_start: float = 0.75, swa_freq: int = 1,
                 centralization_strength: float = 0.9):
        
        # Initialize base optimizer
        self.base_optimizer = base_optimizer_class(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        
        # Initialize centralized SAM
        self.centralized_sam = CentralizedSAM(
            self.base_optimizer, rho=rho, adaptive=adaptive,
            centralization_strength=centralization_strength
        )
        
        # SWA configuration
        self.swa_start = swa_start
        self.swa_freq = swa_freq
        self.swa_model = None
        self.swa_step_count = 0
        
        # Model reference
        self.model = model
        
        # Training state
        self.training_history = []
        self.best_accuracy = 0.0
        self.convergence_patience = 0
        self.max_patience = 50
        
    def step(self, loss_fn, data, target, step: int, max_steps: int = 1000) -> OptimizationState:
        """Execute GC-WASAM step"""
        
        # Execute centralized SAM step
        opt_state = self.centralized_sam.step(
            self.model, loss_fn, data, target, step, max_steps
        )
        
        # Update SWA if in averaging phase
        if step >= int(self.swa_start * max_steps):
            if step % self.swa_freq == 0:
                self._update_swa_model()
        
        # Track training progress
        self.training_history.append(opt_state)
        
        # Update best accuracy and check convergence
        if opt_state.accuracy > self.best_accuracy:
            self.best_accuracy = opt_state.accuracy
            self.convergence_patience = 0
        else:
            self.convergence_patience += 1
        
        return opt_state
    
    def _update_swa_model(self):
        """Update SWA model weights"""
        if self.swa_model is None:
            self.swa_model = type(self.model)(
                *[getattr(self.model, attr) for attr in self.model.__dict__.keys() 
                  if not attr.startswith('_')]
            )
            # Copy architecture but not weights
            for swa_param, param in zip(self.swa_model.parameters(), self.model.parameters()):
                swa_param.data.copy_(param.data)
        
        # Update SWA weights
        self.swa_step_count += 1
        decay = 1.0 / self.swa_step_count
        
        with torch.no_grad():
            for swa_param, param in zip(self.swa_model.parameters(), self.model.parameters()):
                swa_param.mul_(1 - decay).add_(param.data, alpha=decay)
    
    def load_swa_weights(self):
        """Load SWA weights into main model"""
        if self.swa_model is not None:
            with torch.no_grad():
                for param, swa_param in zip(self.model.parameters(), self.swa_model.parameters()):
                    param.data.copy_(swa_param.data)
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        if not self.training_history:
            return {}
        
        recent_states = self.training_history[-10:]  # Last 10 steps
        
        return {
            'current_step': self.training_history[-1].step,
            'current_loss': self.training_history[-1].loss,
            'current_accuracy': self.training_history[-1].accuracy,
            'best_accuracy': self.best_accuracy,
            'avg_recent_loss': np.mean([s.loss for s in recent_states]),
            'avg_recent_accuracy': np.mean([s.accuracy for s in recent_states]),
            'gradient_norm_trend': self._compute_trend([s.gradient_norm for s in recent_states]),
            'sharpness_trend': self._compute_trend([s.sharpness for s in recent_states]),
            'weight_norm': self.training_history[-1].weight_norm,
            'convergence_patience': self.convergence_patience,
            'swa_active': self.swa_model is not None,
            'swa_step_count': self.swa_step_count
        }
    
    def _compute_trend(self, values: List[float]) -> float:
        """Compute trend (slope) of values"""
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values))
        return np.polyfit(x, values, 1)[0]
    
    def should_early_stop(self) -> bool:
        """Check if training should stop early"""
        return self.convergence_patience >= self.max_patience


class GCWASAMLRScheduler:
    """
    Learning rate scheduler specifically for GC-WASAM
    Adjusts learning rate based on sharpness and convergence
    """
    
    def __init__(self, optimizer: GCWASAM, initial_lr: float = 1e-3,
                 min_lr: float = 1e-5, patience: int = 10,
                 factor: float = 0.5):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.patience = patience
        self.factor = factor
        
        self.best_loss = float('inf')
        self.num_bad_epochs = 0
        self.current_lr = initial_lr
        
    def step(self, current_loss: float, current_sharpness: float):
        """Update learning rate based on loss and sharpness"""
        
        # Check if we should reduce LR
        if current_loss < self.best_loss * 0.999:  # Small improvement
            self.best_loss = current_loss
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        
        # Reduce LR if no improvement for patience epochs
        if self.num_bad_epochs >= self.patience:
            self.current_lr = max(self.min_lr, self.current_lr * self.factor)
            
            # Update optimizer learning rate
            for param_group in self.optimizer.base_optimizer.param_groups:
                param_group['lr'] = self.current_lr
            
            self.num_bad_epochs = 0
        
        # Additional adjustment based on sharpness
        if current_sharpness > 0.1:  # High sharpness
            # Reduce LR more aggressively
            sharpness_adjustment = 0.8
            self.current_lr = max(self.min_lr, self.current_lr * sharpness_adjustment)
            
            for param_group in self.optimizer.base_optimizer.param_groups:
                param_group['lr'] = self.current_lr
    
    def get_lr(self) -> float:
        """Get current learning rate"""
        return self.current_lr


# Utility functions for GC-WASAM analysis
def analyze_optimization_landscape(model: nn.Module, loss_fn, 
                                 data: torch.Tensor, target: torch.Tensor,
                                 num_samples: int = 50) -> Dict[str, Any]:
    """Analyze the optimization landscape around current parameters"""
    
    original_loss = loss_fn(model(data), target).item()
    
    # Sample random directions
    param_vec = torch.cat([p.flatten() for p in model.parameters() if p.requires_grad])
    results = []
    
    for i in range(num_samples):
        # Random direction
        direction = torch.randn_like(param_vec)
        direction = direction / direction.norm()
        
        # Sample different step sizes
        for step_size in [1e-4, 1e-3, 1e-2, 1e-1]:
            with torch.no_grad():
                # Perturb parameters
                perturbation = direction * step_size
                param_vec_perturbed = param_vec + perturbation
                
                # Apply perturbation to model
                idx = 0
                for p in model.parameters():
                    if p.requires_grad:
                        p_size = p.numel()
                        p.data.copy_(param_vec_perturbed[idx:idx+p_size].reshape(p.shape))
                        idx += p_size
            
            # Compute loss
            perturbed_loss = loss_fn(model(data), target).item()
            loss_diff = perturbed_loss - original_loss
            
            results.append({
                'step_size': step_size,
                'loss_diff': loss_diff,
                'direction_norm': direction.norm().item()
            })
            
            # Restore original parameters
            with torch.no_grad():
                idx = 0
                for p in model.parameters():
                    if p.requires_grad:
                        p_size = p.numel()
                        p.data.copy_(param_vec[idx:idx+p_size].reshape(p.shape))
                        idx += p_size
    
    # Analyze results
    loss_diffs = [r['loss_diff'] for r in results]
    
    return {
        'original_loss': original_loss,
        'mean_loss_increase': np.mean(loss_diffs),
        'std_loss_increase': np.std(loss_diffs),
        'max_loss_increase': np.max(loss_diffs),
        'min_loss_increase': np.min(loss_diffs),
        'num_samples': num_samples,
        'landscape_smoothness': 1.0 / (np.std(loss_diffs) + 1e-8)
    }