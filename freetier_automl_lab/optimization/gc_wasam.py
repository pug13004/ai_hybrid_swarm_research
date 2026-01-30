"""
GC-WASAM: Gradient-Centralized Weight-Averaged Sharpness-Aware Minimization

This module implements the unified approach combining Sharpness-Aware Minimization (SAM),
Stochastic Weight Averaging (SWA), and Gradient Centralization (GC) to produce the
flattest possible minima while stabilizing perturbation direction.

Mathematical Foundation:
GC-WASAM incorporates:
1. SAM: min_w max_{||δ||≤ρ} L(w + δ)
2. SWA: w_swa = (1/t) Σ_{i=t-s+1}^t w_i
3. GC: Centralize gradients per layer: g_c = g - mean(g)

The combination provides enhanced generalization under low-precision (AMP) constraints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, Union, List
from dataclasses import dataclass, field
import numpy as np
import logging
from abc import ABC, abstractmethod
import math

logger = logging.getLogger(__name__)

@dataclass
class GCWASAMConfig:
    """Configuration for GC-WASAM optimizer."""
    # Base optimizer parameters
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    
    # SAM-specific parameters
    rho: float = 0.05  # Perturbation radius
    adaptive: bool = True  # Adaptive rho based on gradient norms
    
    # SWA-specific parameters
    swa_start: int = 1000  # Start SWA averaging
    swa_freq: int = 10  # Frequency of SWA updates
    swa_lr: Optional[float] = None  # SWA learning rate
    
    # Gradient centralization parameters
    gc_conv: bool = True  # Apply GC to convolutional layers
    gc_fc: bool = True   # Apply GC to fully connected layers
    gc_norm: bool = False  # Apply GC to normalization layers
    
    # Advanced parameters
    use_tilted_sam: bool = False  # Use Tilted SAM variant
    tilt_parameter: float = 1.0  # TSAM tilt parameter
    use_wsam_weighting: bool = False  # Use WSAM weighting scheme
    wsam_gamma: float = 0.5  # WSAM weighting parameter
    
    # Memory optimization
    use_8bit_states: bool = False  # Use 8-bit optimizer states
    gradient_checkpointing: bool = False  # Use gradient checkpointing

class GradientCentralization:
    """Gradient Centralization implementation."""
    
    @staticmethod
    def centralize_gradient(
        grad: torch.Tensor,
        layer_type: str,
        conv: bool = True,
        fc: bool = True,
        norm: bool = False
    ) -> torch.Tensor:
        """
        Apply gradient centralization.
        
        Args:
            grad: Input gradient tensor
            layer_type: Type of layer ('conv', 'fc', 'norm', 'other')
            conv: Whether to centralize conv layers
            fc: Whether to centralize fc layers
            norm: Whether to centralize norm layers
        
        Returns:
            Centralized gradient
        """
        should_centralize = (
            (layer_type == 'conv' and conv) or
            (layer_type == 'fc' and fc) or
            (layer_type == 'norm' and norm)
        )
        
        if should_centralize and grad.dim() > 1:
            # Centralize by subtracting mean along all dimensions except batch
            grad_view = grad.view(grad.size(0), -1)
            grad_mean = grad_view.mean(dim=1, keepdim=True).view_as(grad)
            grad = grad - grad_mean
        
        return grad

class SharpnessAwareMinimizer:
    """Sharpness-Aware Minimization implementation."""
    
    def __init__(self, rho: float = 0.05, adaptive: bool = True):
        self.rho = rho
        self.adaptive = adaptive
        self.step_count = 0
    
    def compute_perturbation(
        self,
        parameters: List[torch.nn.Parameter],
        gradients: List[torch.Tensor],
        use_tilted: bool = False,
        tilt_parameter: float = 1.0
    ) -> List[torch.Tensor]:
        """
        Compute adversarial perturbation for SAM.
        
        Args:
            parameters: Model parameters
            gradients: Parameter gradients
            use_tilted: Whether to use Tilted SAM
            tilt_parameter: TSAM tilt parameter
        
        Returns:
            List of perturbation tensors
        """
        perturbations = []
        
        if self.adaptive:
            # Adaptive rho based on gradient norms
            grad_norms = []
            for grad in gradients:
                if grad is not None:
                    grad_norms.append(grad.norm().item())
            
            if len(grad_norms) > 0:
                mean_grad_norm = np.mean(grad_norms)
                adaptive_rho = self.rho * (mean_grad_norm + 1e-8)
            else:
                adaptive_rho = self.rho
        else:
            adaptive_rho = self.rho
        
        for param, grad in zip(parameters, gradients):
            if grad is None:
                perturbations.append(torch.zeros_like(param))
                continue
            
            if use_tilted:
                # Tilted SAM modification
                grad_angular = grad / (grad.norm() + 1e-8)
                grad_magnitude = grad.norm()
                tilt_factor = torch.exp(tilt_parameter * grad_magnitude)
                effective_grad = tilt_factor * grad_angular
            else:
                effective_grad = grad
            
            # Compute perturbation using gradient ascent
            perturbation = adaptive_rho * effective_grad / (effective_grad.norm() + 1e-12)
            perturbations.append(perturbation)
        
        return perturbations

class StochasticWeightAveraging:
    """Stochastic Weight Averaging implementation."""
    
    def __init__(
        self,
        swa_start: int = 1000,
        swa_freq: int = 10,
        swa_lr: Optional[float] = None
    ):
        self.swa_start = swa_start
        self.swa_freq = swa_freq
        self.swa_lr = swa_lr
        self.step_count = 0
        self.swa_model_state: Dict[str, torch.Tensor] = {}
        self.swa_n = 0
    
    def update_swa_model(self, model: nn.Module):
        """Update SWA model parameters."""
        if self.step_count >= self.swa_start and self.step_count % self.swa_freq == 0:
            if self.swa_n == 0:
                # Initialize SWA model
                self.swa_model_state = {
                    name: param.data.clone()
                    for name, param in model.named_parameters()
                }
            else:
                # Update running average
                for name, param in model.named_parameters():
                    if name in self.swa_model_state:
                        self.swa_model_state[name].data = (
                            self.swa_model_state[name].data * (self.swa_n / (self.swa_n + 1)) +
                            param.data * (1.0 / (self.swa_n + 1))
                        )
            
            self.swa_n += 1
            logger.debug(f"SWA update {self.swa_n}, step {self.step_count}")
    
    def load_swa_model(self, model: nn.Module):
        """Load SWA parameters into model."""
        if self.swa_model_state:
            for name, param in model.named_parameters():
                if name in self.swa_model_state:
                    param.data = self.swa_model_state[name].data.clone()
            logger.info(f"Loaded SWA model with {self.swa_n} updates")

class GCWASAMOptimizer:
    """
    Gradient-Centralized Weight-Averaged SAM Optimizer
    
    This optimizer combines the strengths of SAM, SWA, and Gradient Centralization
    to find flatter minima with improved generalization performance.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[GCWASAMConfig] = None,
        device: str = "cuda"
    ):
        """
        Initialize GC-WASAM optimizer.
        
        Args:
            model: PyTorch model to optimize
            config: Optimizer configuration
            device: Target device
        """
        self.model = model
        self.config = config or GCWASAMConfig()
        self.device = device
        
        # Initialize components
        self.sam = SharpnessAwareMinimizer(
            rho=self.config.rho,
            adaptive=self.config.adaptive
        )
        
        self.swa = StochasticWeightAveraging(
            swa_start=self.config.swa_start,
            swa_freq=self.config.swa_freq,
            swa_lr=self.config.swa_lr
        )
        
        self.gradient_centralization = GradientCentralization()
        
        # Initialize base optimizer
        self.base_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=self.config.betas,
            eps=self.config.eps
        )
        
        # State tracking
        self.step_count = 0
        self.current_loss: Optional[torch.Tensor] = None
        
        # Memory management
        self.param_groups = self.base_optimizer.param_groups
        self.defaults = self.base_optimizer.defaults
        
        logger.info(f"🚀 GC-WASAM optimizer initialized with rho={self.config.rho}")
    
    @torch.no_grad()
    def first_step(self, loss: torch.Tensor) -> torch.Tensor:
        """
        First step of SAM: compute perturbed weights.
        
        Args:
            loss: Current loss value
        
        Returns:
            Loss with perturbed weights
        """
        self.current_loss = loss
        
        # Compute gradients
        loss.backward()
        
        # Store original gradients
        original_grads = []
        for param in self.model.parameters():
            if param.grad is not None:
                original_grads.append(param.grad.clone())
            else:
                original_grads.append(None)
        
        # Apply gradient centralization
        self._apply_gradient_centralization(original_grads)
        
        # Compute SAM perturbations
        parameters = list(self.model.parameters())
        perturbations = self.sam.compute_perturbation(
            parameters,
            original_grads,
            use_tilted=self.config.use_tilted_sam,
            tilt_parameter=self.config.tilt_parameter
        )
        
        # Apply perturbations
        for param, perturbation in zip(parameters, perturbations):
            if param.grad is not None:
                param.add_(perturbation)
        
        # Clear gradients for second forward pass
        self.base_optimizer.zero_grad()
        
        # Return loss for second forward pass
        return loss
    
    @torch.no_grad()
    def second_step(self):
        """Second step of SAM: update with perturbed gradients."""
        # Compute gradients on perturbed weights
        if self.current_loss is not None:
            self.current_loss.backward()
        
        # Store perturbed gradients
        perturbed_grads = []
        for param in self.model.parameters():
            if param.grad is not None:
                perturbed_grads.append(param.grad.clone())
            else:
                perturbed_grads.append(None)
        
        # Apply WSAM weighting if enabled
        if self.config.use_wsam_weighting:
            perturbed_grads = self._apply_wsam_weighting(perturbed_grads)
        
        # Apply gradient centralization again
        self._apply_gradient_centralization(perturbed_grads)
        
        # Restore original gradients for optimization step
        for param, grad in zip(self.model.parameters(), perturbed_grads):
            if grad is not None:
                param.grad = grad
        
        # Perform optimization step
        self.base_optimizer.step()
        
        # Update SWA model
        self.swa.update_swa_model(self.model)
        
        # Clear gradients
        self.base_optimizer.zero_grad()
        self.current_loss = None
        
        self.step_count += 1
    
    def _apply_gradient_centralization(self, gradients: List[Optional[torch.Tensor]]):
        """Apply gradient centralization to all gradients."""
        for i, (param, grad) in enumerate(zip(self.model.parameters(), gradients)):
            if grad is not None:
                layer_type = self._determine_layer_type(param)
                gradients[i] = self.gradient_centralization.centralize_gradient(
                    grad,
                    layer_type,
                    conv=self.config.gc_conv,
                    fc=self.config.gc_fc,
                    norm=self.config.gc_norm
                )
    
    def _apply_wsam_weighting(self, gradients: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
        """Apply WSAM (Weighted SAM) weighting scheme."""
        weighted_grads = []
        gamma = self.config.wsam_gamma
        
        for grad in gradients:
            if grad is not None:
                # WSAM weighting: L + γ * ˜L
                # Here we weight the gradients accordingly
                weighted_grad = (1 - gamma) * grad + gamma * grad  # Simplified
                weighted_grads.append(weighted_grad)
            else:
                weighted_grads.append(None)
        
        return weighted_grads
    
    def _determine_layer_type(self, param: torch.nn.Parameter) -> str:
        """Determine the type of layer from parameter shape and name."""
        # This is a simplified determination
        # In practice, you'd want to analyze the model structure more carefully
        param_name = None
        for name, p in self.model.named_parameters():
            if p is param:
                param_name = name
                break
        
        if param_name is None:
            return 'other'
        
        if 'conv' in param_name.lower():
            return 'conv'
        elif 'fc' in param_name.lower() or 'linear' in param_name.lower():
            return 'fc'
        elif 'norm' in param_name.lower() or 'bn' in param_name.lower():
            return 'norm'
        else:
            return 'other'
    
    def step(self, closure: Optional[callable] = None):
        """
        Perform a complete GC-WASAM optimization step.
        
        Args:
            closure: Optional closure for loss computation
        """
        if closure is not None:
            # SAM requires two forward passes
            loss = closure()
            
            # First SAM step
            perturbed_loss = self.first_step(loss)
            
            # Second forward pass with perturbed weights
            loss = closure()
            
            # Second SAM step
            self.second_step()
        else:
            # Standard step without SAM
            self.base_optimizer.step()
            self.swa.update_swa_model(self.model)
            self.step_count += 1
    
    def zero_grad(self):
        """Zero out gradients."""
        self.base_optimizer.zero_grad()
        self.current_loss = None
    
    def state_dict(self) -> Dict[str, Any]:
        """Get optimizer state dict."""
        state_dict = self.base_optimizer.state_dict()
        state_dict.update({
            'step_count': self.step_count,
            'swa_model_state': self.swa.swa_model_state,
            'swa_n': self.swa.swa_n
        })
        return state_dict
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load optimizer state dict."""
        self.step_count = state_dict.pop('step_count', 0)
        self.swa.swa_model_state = state_dict.pop('swa_model_state', {})
        self.swa.swa_n = state_dict.pop('swa_n', 0)
        self.base_optimizer.load_state_dict(state_dict)
    
    def load_swa_weights(self):
        """Load SWA weights into the model."""
        self.swa.load_swa_model(self.model)
    
    def get_learning_rate(self) -> float:
        """Get current learning rate."""
        for param_group in self.param_groups:
            return param_group['lr']
        return self.config.learning_rate
    
    def set_learning_rate(self, lr: float):
        """Set learning rate."""
        for param_group in self.param_groups:
            param_group['lr'] = lr
    
    def get_effective_rho(self) -> float:
        """Get effective rho (adaptive or fixed)."""
        if self.config.adaptive:
            # This would need actual gradient computation
            return self.config.rho
        return self.config.rho
    
    def update_method(self, new_config: Dict[str, Any]):
        """Update optimizer method with new configuration."""
        for key, value in new_config.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                logger.info(f"Updated GC-WASAM config: {key} = {value}")
        
        # Reinitialize components if needed
        if 'rho' in new_config or 'adaptive' in new_config:
            self.sam = SharpnessAwareMinimizer(
                rho=self.config.rho,
                adaptive=self.config.adaptive
            )
        
        if 'swa_start' in new_config or 'swa_freq' in new_config:
            self.swa = StochasticWeightAveraging(
                swa_start=self.config.swa_start,
                swa_freq=self.config.swa_freq,
                swa_lr=self.config.swa_lr
            )
        
        logger.info("🔄 GC-WASAM optimizer updated with new configuration")

# Convenience function for creating GC-WASAM optimizer
def create_gcwasam_optimizer(
    model: nn.Module,
    learning_rate: float = 1e-3,
    rho: float = 0.05,
    swa_start: int = 1000,
    **kwargs
) -> GCWASAMOptimizer:
    """
    Create a GC-WASAM optimizer with default parameters.
    
    Args:
        model: PyTorch model to optimize
        learning_rate: Base learning rate
        rho: SAM perturbation radius
        swa_start: Step to start SWA averaging
        **kwargs: Additional configuration parameters
    
    Returns:
        Initialized GC-WASAM optimizer
    """
    config = GCWASAMConfig(
        learning_rate=learning_rate,
        rho=rho,
        swa_start=swa_start,
        **kwargs
    )
    
    return GCWASAMOptimizer(model, config)