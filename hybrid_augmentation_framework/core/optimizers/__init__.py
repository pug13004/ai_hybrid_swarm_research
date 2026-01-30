"""
Advanced optimizers for the hybrid augmentation framework.

Implements Sharpness-Aware Minimization (SAM), AdaBelief, and Lookahead
optimizers for improved generalization and training stability.
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
import math
from typing import Callable, Iterable, List, Optional, Tuple, Union
from abc import ABC, abstractmethod


class SAM(Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.
    
    Implements the SAM algorithm from "Sharpness-aware Minimization for 
    Efficiently Improving Generalization" (Foret et al., 2021).
    
    SAM seeks parameters that lie in neighborhoods having uniformly low loss,
    resulting in improved generalization through flat minima optimization.
    """
    
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer: torch.optim.Optimizer,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs
    ):
        """
        Initialize SAM optimizer.
        
        Args:
            params: Model parameters to optimize
            base_optimizer: Base optimizer (SGD, Adam, etc.)
            rho: Radius of the neighborhood for adversarial perturbation
            adaptive: Whether to use adaptive perturbation scaling
            **kwargs: Additional arguments passed to base optimizer
        """
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        
        # Store SAM-specific parameters
        for group in self.param_groups:
            group.setdefault('rho', rho)
            group.setdefault('adaptive', adaptive)
    
    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        """
        First SAM step: compute adversarial perturbation.
        
        Args:
            zero_grad: Whether to zero gradients after this step
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None:
                    continue
                self.state[p]['old_p'] = p.data.clone()
                # Apply adversarial perturbation
                e_w = (torch.randn_like(p) * p.grad).sign() * p.grad
                if group['adaptive']:
                    e_w = e_w * (p.abs() + 1e-12)
                p.add_(e_w, alpha=scale)
        
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """
        Second SAM step: standard optimizer update.
        
        Args:
            zero_grad: Whether to zero gradients after this step
        """
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                # Restore original parameters
                p.data = self.state[p]['old_p']
        
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[torch.Tensor]:
        """
        Perform a complete SAM optimization step.
        
        Args:
            closure: Closure for re-evaluating loss
            
        Returns:
            Loss value if closure is provided
        """
        assert closure is not None, "SAM requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # Enable gradient
        
        # First step: adversarial perturbation
        self.first_step(zero_grad=True)
        
        # Re-evaluate loss with perturbed parameters
        loss = closure()
        
        # Second step: standard optimization
        self.second_step(zero_grad=True)
        
        return loss
    
    def _grad_norm(self) -> torch.Tensor:
        """Compute gradient norm for perturbation scaling."""
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group['adaptive'] else 1.0) * p.grad).norm().to(p.device)
                for group in self.param_groups for p in group['params']
                if p.grad is not None
            ]),
            p=2
        )
        return norm
    
    def load_state_dict(self, state_dict: dict) -> None:
        """Load optimizer state."""
        super().load_state_dict(state_dict)
        self.base_optimizer.load_state_dict(state_dict['base_optimizer'])


class AdaBelief(Optimizer):
    """
    AdaBelief optimizer implementation.
    
    Based on "AdaBelief Optimizer: Adapting Stepsizes by the Belief in 
    Observed Gradients" (Zhuang et al., 2020).
    
    AdaBelief achieves fast convergence like adaptive methods and good 
    generalization like SGD by adapting step sizes based on belief in gradients.
    """
    
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        decouple_weight_decay: bool = True,
        rectify: bool = True,
        fixed_decay: bool = False,
        weight_decouple: bool = True,
        **kwargs
    ):
        """
        Initialize AdaBelief optimizer.
        
        Args:
            params: Model parameters to optimize
            lr: Learning rate
            betas: Coefficients for running averages
            eps: Term added to denominator for numerical stability
            weight_decay: Weight decay coefficient
            amsgrad: Whether to use AMSGrad variant
            decouple_weight_decay: Whether to decouple weight decay
            rectify: Whether to rectify the second moment
            fixed_decay: Whether to use fixed decay rate
            weight_decouple: Alternative weight decay decoupling
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            decouple_weight_decay=decouple_weight_decay,
            rectify=rectify,
            fixed_decay=fixed_decay,
            weight_decouple=weight_decouple
        )
        super(AdaBelief, self).__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None) -> Optional[torch.Tensor]:
        """
        Perform a single optimization step.
        
        Args:
            closure: Closure for re-evaluating loss
            
        Returns:
            Loss value if closure is provided
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdaBelief does not support sparse gradients')
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values (belief)
                    state['exp_avg_var'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if group['amsgrad']:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_var'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                exp_avg, exp_avg_var = state['exp_avg'], state['exp_avg_var']
                beta1, beta2 = group['betas']
                state['step'] += 1
                
                # Decay the first and second moment running average coefficient
                # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # v_t = beta2 * v_{t-1} + (1 - beta2) * (g_t - m_t)^2
                grad_residual = grad - exp_avg
                exp_avg_var.mul_(beta2).addcmul_(grad_residual, grad_residual, value=1 - beta2)
                
                if group['amsgrad']:
                    max_exp_avg_var = state['max_exp_avg_var']
                    torch.max(max_exp_avg_var, exp_avg_var, out=max_exp_avg_var)
                    denom = (max_exp_avg_var.sqrt()).add_(group['eps'])
                else:
                    denom = (exp_avg_var.sqrt()).add_(group['eps'])
                
                # Update step with bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                step_size = group['lr'] / bias_correction1
                
                if group['weight_decouple']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                else:
                    grad.add_(p, alpha=group['weight_decay'])
                
                # Apply weight decay if decoupled
                if group['decouple_weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                
                p.addcdiv_(exp_avg, denom, value=-step_size)
        
        return loss


class Lookahead(Optimizer):
    """
    Lookahead optimizer wrapper.
    
    Based on "Lookahead Optimizer: k steps forward, 1 step back" 
    (Zhang et al., 2019).
    
    Lookahead periodically synchronizes fast weights (updated by inner optimizer)
    with slow weights, improving stability and generalization.
    """
    
    def __init__(
        self,
        base_optimizer: torch.optim.Optimizer,
        k: int = 5,
        alpha: float = 0.5,
        pullback_momentum: str = "none"
    ):
        """
        Initialize Lookahead optimizer.
        
        Args:
            base_optimizer: Base optimizer to wrap
            k: Number of fast steps between slow updates
            alpha: Slow weights interpolation factor
            pullback_momentum: How to handle momentum after pullback
        """
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.k = k
        self.alpha = alpha
        self.pullback_momentum = pullback_momentum
        self.step_count = 0
        
        # Initialize slow weights
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['slow_params'] = torch.clone(p.data).detach()
        
    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[torch.Tensor]:
        """
        Perform a single optimization step.
        
        Args:
            closure: Closure for re-evaluating loss
            
        Returns:
            Loss value if closure is provided
        """
        loss = self.base_optimizer.step(closure)
        self.step_count += 1
        
        if self.step_count % self.k == 0:
            self._update_slow_weights()
        
        return loss
    
    @torch.no_grad()
    def _update_slow_weights(self):
        """Update slow weights by interpolating with fast weights."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                state = self.state[p]
                slow_p = state['slow_params']
                
                # Pull back momentum if specified
                if self.pullback_momentum == "pullback":
                    inner_state = self.base_optimizer.state.get(p, {})
                    if 'momentum_buffer' in inner_state:
                        inner_state['momentum_buffer'] = inner_state['momentum_buffer'].mul_(self.alpha).add_(
                            p.data.sub(slow_p), alpha=1 - self.alpha
                        )
                
                # Update slow weights
                slow_p.add_(p.data.sub(slow_p), alpha=self.alpha)
                
                # Reset fast weights to slow weights
                p.data.copy_(slow_p)
    
    def zero_grad(self):
        """Zero gradients of the base optimizer."""
        self.base_optimizer.zero_grad()
    
    def state_dict(self):
        """Get optimizer state."""
        state_dict = self.base_optimizer.state_dict()
        state_dict['lookahead_step_count'] = self.step_count
        return state_dict
    
    def load_state_dict(self, state_dict):
        """Load optimizer state."""
        self.step_count = state_dict.get('lookahead_step_count', 0)
        self.base_optimizer.load_state_dict(state_dict)


class SAMAdaBelief:
    """
    Combined SAM + AdaBelief optimizer with Lookahead.
    
    This class combines the benefits of all three optimizers:
    - SAM for flat minima optimization
    - AdaBelief for adaptive learning rates
    - Lookahead for stability and generalization
    """
    
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        rho: float = 0.05,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        k: int = 5,
        alpha: float = 0.5,
        **kwargs
    ):
        """
        Initialize combined optimizer.
        
        Args:
            params: Model parameters to optimize
            lr: Learning rate
            rho: SAM neighborhood radius
            betas: AdaBelief beta coefficients
            eps: Numerical stability term
            weight_decay: Weight decay coefficient
            k: Lookahead synchronization steps
            alpha: Lookahead interpolation factor
        """
        # Create AdaBelief optimizer
        adabelief = AdaBelief(
            params=params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            **kwargs
        )
        
        # Wrap with Lookahead
        lookahead = Lookahead(adabelief, k=k, alpha=alpha)
        
        # Wrap with SAM
        self.optimizer = SAM(params, lookahead, rho=rho, **kwargs)
    
    def step(self, closure: Optional[Callable] = None) -> Optional[torch.Tensor]:
        """Perform optimization step."""
        return self.optimizer.step(closure)
    
    def zero_grad(self):
        """Zero gradients."""
        self.optimizer.zero_grad()
    
    def state_dict(self):
        """Get optimizer state."""
        return self.optimizer.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load optimizer state."""
        self.optimizer.load_state_dict(state_dict)


def create_optimizer(
    name: str,
    params: Iterable[torch.nn.Parameter],
    **kwargs
) -> torch.optim.Optimizer:
    """
    Factory function to create optimizers.
    
    Args:
        name: Optimizer name
        params: Parameters to optimize
        **kwargs: Optimizer-specific arguments
        
    Returns:
        Configured optimizer instance
    """
    if name.lower() == 'sam':
        base_opt_name = kwargs.pop('base_optimizer', 'sgd')
        base_optimizer = create_optimizer(base_opt_name, params, **kwargs)
        return SAM(params, base_optimizer, **kwargs)
    elif name.lower() == 'adabelief':
        return AdaBelief(params, **kwargs)
    elif name.lower() == 'lookahead':
        base_opt_name = kwargs.pop('base_optimizer', 'sgd')
        base_optimizer = create_optimizer(base_opt_name, params, **kwargs)
        return Lookahead(base_optimizer, **kwargs)
    elif name.lower() == 'sam_adabelief':
        return SAMAdaBelief(params, **kwargs)
    elif name.lower() == 'sgd':
        return torch.optim.SGD(params, **kwargs)
    elif name.lower() == 'adam':
        return torch.optim.Adam(params, **kwargs)
    elif name.lower() == 'adamw':
        return torch.optim.AdamW(params, **kwargs)
    else:
        # Fallback to torch optimizers
        if hasattr(torch.optim, name):
            return getattr(torch.optim, name)(params, **kwargs)
        else:
            raise ValueError(f"Unknown optimizer: {name}")


# Optimizer registry for easy access
OPTIMIZER_REGISTRY = {
    'sam': lambda params, **kwargs: SAM(
        params, 
        create_optimizer(kwargs.pop('base_optimizer', 'sgd'), params, **kwargs),
        **kwargs
    ),
    'adabelief': AdaBelief,
    'lookahead': lambda params, **kwargs: Lookahead(
        create_optimizer(kwargs.pop('base_optimizer', 'sgd'), params, **kwargs),
        **kwargs
    ),
    'sam_adabelief': SAMAdaBelief,
    'sgd': torch.optim.SGD,
    'adam': torch.optim.Adam,
    'adamw': torch.optim.AdamW,
}


def get_available_optimizers() -> List[str]:
    """Get list of available optimizer names."""
    return list(OPTIMIZER_REGISTRY.keys())


def register_optimizer(name: str, optimizer_class):
    """
    Register a new optimizer class.
    
    Args:
        name: Optimizer name
        optimizer_class: Optimizer class or constructor function
    """
    OPTIMIZER_REGISTRY[name] = optimizer_class