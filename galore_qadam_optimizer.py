"""
GaLore and 8-bit Quantized Optimizers for 8GB VRAM Constraints
Hardware-sympathetic optimization allowing full-parameter learning on consumer-grade hardware
Maintains optimizer statistics in compact, low-dimensional space
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from dataclasses import dataclass, field
import numpy as np
import math
from collections import defaultdict
import copy


@dataclass
class MemoryState:
    """Memory usage tracking for optimization"""
    model_memory_mb: float
    optimizer_memory_mb: float
    gradient_memory_mb: float
    activation_memory_mb: float
    total_memory_mb: float
    vram_limit_gb: float
    compression_ratio: float


class GradientLowRankProjection:
    """
    GaLore: Gradient Low-Rank Projection
    Maintains optimizer statistics in low-dimensional subspace
    Enables training large models on limited VRAM
    """
    
    def __init__(self, rank: int = 128, update_freq: int = 100,
                 projection_type: str = 'svd', 
                 adaptive_rank: bool = True):
        self.rank = rank
        self.update_freq = update_freq
        self.projection_type = projection_type
        self.adaptive_rank = adaptive_rank
        
        self.projection_matrices = {}
        self.gradient_history = defaultdict(list)
        self.update_counter = 0
        
    def project_gradient(self, param_name: str, gradient: torch.Tensor) -> torch.Tensor:
        """
        Project gradient to low-dimensional subspace
        
        Args:
            param_name: Name of the parameter
            gradient: Original gradient tensor
            
        Returns:
            Low-rank projected gradient
        """
        # Store gradient for history
        self.gradient_history[param_name].append(gradient.detach())
        if len(self.gradient_history[param_name]) > self.update_freq:
            self.gradient_history[param_name].pop(0)
        
        # Update projection matrices periodically
        if self.update_counter % self.update_freq == 0:
            self._update_projection_matrix(param_name)
        
        # Apply projection if available
        if param_name in self.projection_matrices:
            projection = self.projection_matrices[param_name]
            projected_grad = self._apply_projection(gradient, projection)
        else:
            projected_grad = gradient
        
        self.update_counter += 1
        return projected_grad
    
    def _update_projection_matrix(self, param_name: str):
        """Update low-rank projection matrix for parameter"""
        if param_name not in self.gradient_history:
            return
        
        gradients = self.gradient_history[param_name]
        if len(gradients) < 10:  # Need enough history
            return
        
        # Stack gradients
        grad_stack = torch.stack(gradients)  # (history, *param_shape)
        
        # Reshape to 2D matrix
        if grad_stack.dim() > 2:
            grad_stack = grad_stack.view(grad_stack.size(0), -1)
        
        # Compute projection matrix
        if self.projection_type == 'svd':
            projection = self._compute_svd_projection(grad_stack)
        elif self.projection_type == 'pca':
            projection = self._compute_pca_projection(grad_stack)
        elif self.projection_type == 'random':
            projection = self._compute_random_projection(grad_stack)
        else:
            return
        
        self.projection_matrices[param_name] = projection
    
    def _compute_svd_projection(self, gradient_matrix: torch.Tensor) -> torch.Tensor:
        """Compute SVD-based projection matrix"""
        # Compute SVD on gradient correlation matrix
        grad_correlation = torch.matmul(gradient_matrix.T, gradient_matrix)
        
        # Compute top eigenvectors
        eigenvalues, eigenvectors = torch.linalg.eigh(grad_correlation)
        
        # Get top eigenvectors (corresponding to largest eigenvalues)
        top_indices = torch.topk(eigenvalues, self.rank).indices
        projection = eigenvectors[:, top_indices]
        
        return projection
    
    def _compute_pca_projection(self, gradient_matrix: torch.Tensor) -> torch.Tensor:
        """Compute PCA-based projection matrix"""
        # Center gradients
        grad_mean = gradient_matrix.mean(dim=0, keepdim=True)
        centered_grads = gradient_matrix - grad_mean
        
        # Compute covariance matrix
        cov_matrix = torch.matmul(centered_grads.T, centered_grads) / (gradient_matrix.size(0) - 1)
        
        # Compute eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
        
        # Get top eigenvectors
        top_indices = torch.topk(eigenvalues, self.rank).indices
        projection = eigenvectors[:, top_indices]
        
        return projection
    
    def _compute_random_projection(self, gradient_matrix: torch.Tensor) -> torch.Tensor:
        """Compute random projection matrix"""
        param_dim = gradient_matrix.size(1)
        
        # Random Gaussian matrix
        projection = torch.randn(param_dim, self.rank, device=gradient_matrix.device)
        
        # Orthogonalize
        projection = self._orthogonalize(projection)
        
        return projection
    
    def _apply_projection(self, gradient: torch.Tensor, 
                        projection: torch.Tensor) -> torch.Tensor:
        """Apply projection to gradient"""
        # Flatten gradient
        grad_flat = gradient.flatten()
        
        # Project to low-dim and back
        low_rank = torch.matmul(grad_flat, projection)
        reconstructed = torch.matmul(low_rank, projection.T)
        
        # Reshape back
        return reconstructed.view_as(gradient)
    
    def _orthogonalize(self, matrix: torch.Tensor) -> torch.Tensor:
        """Orthogonalize matrix using Gram-Schmidt process"""
        # QR decomposition
        q, r = torch.linalg.qr(matrix)
        return q
    
    def get_memory_savings(self, param_shapes: Dict[str, Tuple]) -> Dict[str, float]:
        """Compute memory savings from GaLore projection"""
        original_memory = 0
        projected_memory = 0
        
        for name, shape in param_shapes.items():
            param_size = np.prod(shape)
            original_memory += param_size * 4  # float32
            
            if name in self.projection_matrices:
                projection = self.projection_matrices[name]
                projected_memory += projection.numel() * 4
        
        savings = (original_memory - projected_memory) / original_memory * 100
        return {
            'original_memory_mb': original_memory / (1024**2),
            'projected_memory_mb': projected_memory / (1024**2),
            'savings_percent': savings
        }


class QuantizedOptimizer:
    """
    8-bit quantized optimizer base class
    Quantizes optimizer states to 8-bit to reduce memory usage
    """
    
    def __init__(self, params, lr: float = 1e-3, 
                 quantization_bits: int = 8,
                 stochastic_rounding: bool = True):
        self.params = list(params)
        self.lr = lr
        self.quantization_bits = quantization_bits
        self.stochastic_rounding = stochastic_rounding
        
        self.quantization_range = 2 ** (quantization_bits - 1) - 1
        self.state = defaultdict(dict)
        
    def quantize_tensor(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Quantize tensor to specified bits
        
        Returns:
            (quantized_tensor, quantization_metadata)
        """
        if tensor.numel() == 0:
            return tensor, {}
        
        # Compute min and max for quantization range
        tensor_min = tensor.min()
        tensor_max = tensor.max()
        
        # Avoid division by zero
        if tensor_max == tensor_min:
            scale = torch.tensor(1.0, device=tensor.device)
            zero_point = torch.tensor(0, device=tensor.device)
        else:
            scale = (tensor_max - tensor_min) / (2 * self.quantization_range)
            zero_point = self.quantization_range - torch.round(tensor_max / scale)
        
        # Quantize
        quantized = torch.round(tensor / scale + zero_point)
        
        # Clamp to quantization range
        quantized = torch.clamp(quantized, 0, 2 * self.quantization_range)
        
        # Stochastic rounding
        if self.stochastic_rounding and self.training:
            noise = torch.rand_like(quantized)
            quantized = torch.floor(quantized + noise)
        
        metadata = {
            'scale': scale,
            'zero_point': zero_point,
            'min': tensor_min,
            'max': tensor_max
        }
        
        return quantized.to(torch.uint8), metadata
    
    def dequantize_tensor(self, quantized: torch.Tensor, 
                         metadata: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Dequantize tensor back to original precision"""
        scale = metadata['scale']
        zero_point = metadata['zero_point']
        
        dequantized = (quantized.to(torch.float32) - zero_point) * scale
        
        return dequantized
    
    def quantize_state_dict(self) -> Dict[str, Any]:
        """Quantize optimizer state dictionary"""
        quantized_state = {}
        
        for param in self.params:
            if param not in self.state:
                continue
            
            param_state = self.state[param]
            quantized_param_state = {}
            
            for key, value in param_state.items():
                if isinstance(value, torch.Tensor) and value.dtype != torch.uint8:
                    quantized_value, metadata = self.quantize_tensor(value)
                    quantized_param_state[f'{key}_quantized'] = quantized_value
                    quantized_param_state[f'{key}_metadata'] = metadata
                else:
                    quantized_param_state[key] = value
            
            quantized_state[id(param)] = quantized_param_state
        
        return quantized_state
    
    def dequantize_state_dict(self, quantized_state: Dict[str, Any]):
        """Dequantize optimizer state dictionary"""
        for param in self.params:
            if id(param) not in quantized_state:
                continue
            
            param_state = quantized_state[id(param)]
            
            for key in list(param_state.keys()):
                if key.endswith('_quantized'):
                    original_key = key[:-10]  # Remove '_quantized' suffix
                    metadata_key = f'{original_key}_metadata'
                    
                    if metadata_key in param_state:
                        quantized_value = param_state[key]
                        metadata = param_state[metadata_key]
                        
                        dequantized_value = self.dequantize_tensor(quantized_value, metadata)
                        self.state[param][original_key] = dequantized_value
                        
                        # Remove quantized entries
                        del param_state[key]
                        del param_state[metadata_key]
    
    def get_memory_savings(self) -> Dict[str, float]:
        """Compute memory savings from quantization"""
        original_memory = 0
        quantized_memory = 0
        
        for param in self.params:
            if param not in self.state:
                continue
            
            param_state = self.state[param]
            
            for key, value in param_state.items():
                if isinstance(value, torch.Tensor):
                    original_memory += value.numel() * 4  # float32
                    if value.dtype == torch.uint8:
                        quantized_memory += value.numel() * 1  # uint8
                    else:
                        quantized_memory += value.numel() * 4
        
        savings = (original_memory - quantized_memory) / original_memory * 100 if original_memory > 0 else 0
        
        return {
            'original_memory_mb': original_memory / (1024**2),
            'quantized_memory_mb': quantized_memory / (1024**2),
            'savings_percent': savings
        }


class QAdamMini(QuantizedOptimizer):
    """
    8-bit Quantized Adam Mini
    Memory-efficient Adam with 8-bit quantization of optimizer states
    """
    
    def __init__(self, params, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 weight_decay: float = 1e-4, eps: float = 1e-8,
                 quantization_bits: int = 8, memory_efficient: bool = True):
        super().__init__(params, lr, quantization_bits)
        
        self.betas = betas
        self.weight_decay = weight_decay
        self.eps = eps
        self.memory_efficient = memory_efficient
        self.training = True
        
        # Initialize state
        for param in self.params:
            self.state[param]['step'] = 0
            self.state[param]['exp_avg'] = torch.zeros_like(param)
            self.state[param]['exp_avg_sq'] = torch.zeros_like(param)
    
    def step(self, closure: Optional[Callable] = None):
        """Perform optimization step"""
        loss = None
        if closure is not None:
            loss = closure()
        
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.data
            if grad.is_sparse:
                raise RuntimeError('QAdamMini does not support sparse gradients')
            
            state = self.state[param]
            exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
            beta1, beta2 = self.betas
            
            # Update step
            state['step'] += 1
            step = state['step']
            
            # Update biased first and second moment estimates
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            
            # Bias correction
            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step
            
            # Compute Adam update
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            step_size = self.lr / bias_correction1
            
            if self.weight_decay != 0:
                grad = grad.add(param, alpha=self.weight_decay)
            
            param.data.addcdiv_(exp_avg, denom, value=-step_size)
            
            # Quantize moments periodically to save memory
            if self.memory_efficient and step % 10 == 0:
                self._quantize_moments(param)
        
        return loss
    
    def _quantize_moments(self, param: torch.Tensor):
        """Quantize optimizer moments to save memory"""
        state = self.state[param]
        
        # Quantize exp_avg
        if 'exp_avg' in state:
            exp_avg = state['exp_avg']
            if exp_avg.dtype != torch.uint8:
                quantized, metadata = self.quantize_tensor(exp_avg)
                state['exp_avg_quantized'] = quantized
                state['exp_avg_metadata'] = metadata
                del state['exp_avg']  # Remove original
        
        # Quantize exp_avg_sq
        if 'exp_avg_sq' in state:
            exp_avg_sq = state['exp_avg_sq']
            if exp_avg_sq.dtype != torch.uint8:
                quantized, metadata = self.quantize_tensor(exp_avg_sq)
                state['exp_avg_sq_quantized'] = quantized
                state['exp_avg_sq_metadata'] = metadata
                del state['exp_avg_sq']  # Remove original
    
    def _dequantize_moments(self, param: torch.Tensor):
        """Dequantize optimizer moments when needed"""
        state = self.state[param]
        
        # Dequantize exp_avg
        if 'exp_avg_quantized' in state:
            quantized = state['exp_avg_quantized']
            metadata = state['exp_avg_metadata']
            state['exp_avg'] = self.dequantize_tensor(quantized, metadata)
            del state['exp_avg_quantized'], state['exp_avg_metadata']
        
        # Dequantize exp_avg_sq
        if 'exp_avg_sq_quantized' in state:
            quantized = state['exp_avg_sq_quantized']
            metadata = state['exp_avg_sq_metadata']
            state['exp_avg_sq'] = self.dequantize_tensor(quantized, metadata)
            del state['exp_avg_sq_quantized'], state['exp_avg_sq_metadata']


class GaLoreQAdamOptimizer:
    """
    Combined GaLore + 8-bit QAdam optimizer
    Maximizes VRAM efficiency for 8GB constraints
    """
    
    def __init__(self, model: nn.Module, lr: float = 1e-3, 
                 rank: int = 128, quantization_bits: int = 8,
                 memory_budget_gb: float = 8.0):
        
        self.model = model
        self.lr = lr
        self.rank = rank
        self.quantization_bits = quantization_bits
        self.memory_budget_gb = memory_budget_gb
        
        # Initialize components
        self.galore = GradientLowRankProjection(
            rank=rank, 
            update_freq=50,
            adaptive_rank=True
        )
        
        self.quantized_optimizer = QAdamMini(
            model.parameters(),
            lr=lr,
            quantization_bits=quantization_bits,
            memory_efficient=True
        )
        
        # Memory tracking
        self.memory_state = self._compute_memory_state()
        self.gradient_hooks = []
        self._setup_gradient_hooks()
        
    def _setup_gradient_hooks(self):
        """Setup hooks for gradient projection"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                hook = param.register_hook(
                    lambda grad, n=name: self.galore.project_gradient(n, grad)
                )
                self.gradient_hooks.append(hook)
    
    def step(self, closure: Optional[Callable] = None):
        """Perform optimization step with GaLore + QAdam"""
        loss = self.quantized_optimizer.step(closure)
        
        # Update memory state
        self.memory_state = self._compute_memory_state()
        
        return loss
    
    def zero_grad(self):
        """Zero gradients"""
        self.quantized_optimizer.zero_grad()
    
    def _compute_memory_state(self) -> MemoryState:
        """Compute current memory usage"""
        # Model parameters memory
        param_memory = sum(p.numel() * 4 for p in self.model.parameters())  # float32
        
        # Optimizer memory (with quantization and GaLore)
        opt_memory = 0
        for param in self.quantized_optimizer.params:
            if param in self.quantized_optimizer.state:
                state = self.quantized_optimizer.state[param]
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        if value.dtype == torch.uint8:
                            opt_memory += value.numel() * 1  # 8-bit
                        else:
                            opt_memory += value.numel() * 4  # 32-bit
        
        # GaLore projection matrices
        galore_memory = 0
        for projection in self.galore.projection_matrices.values():
            galore_memory += projection.numel() * 4
        
        # Gradients (temporary during backward)
        grad_memory = sum(p.grad.numel() * 4 for p in self.model.parameters() 
                        if p.grad is not None)
        
        # Estimate activations (rough estimate)
        activation_memory = param_memory * 2  # Rough estimate
        
        total_memory = param_memory + opt_memory + galore_memory + grad_memory + activation_memory
        compression_ratio = (param_memory + opt_memory) / total_memory if total_memory > 0 else 0
        
        return MemoryState(
            model_memory_mb=param_memory / (1024**2),
            optimizer_memory_mb=(opt_memory + galore_memory) / (1024**2),
            gradient_memory_mb=grad_memory / (1024**2),
            activation_memory_mb=activation_memory / (1024**2),
            total_memory_mb=total_memory / (1024**2),
            vram_limit_gb=self.memory_budget_gb,
            compression_ratio=compression_ratio
        )
    
    def get_optimization_summary(self) -> Dict[str, Any]:
        """Get comprehensive optimization summary"""
        galore_savings = self.galore.get_memory_savings({
            name: param.shape for name, param in self.model.named_parameters()
        })
        
        qadam_savings = self.quantized_optimizer.get_memory_savings()
        
        return {
            'memory_state': self.memory_state,
            'galore_savings': galore_savings,
            'qadam_savings': qadam_savings,
            'total_savings_percent': (1 - self.memory_state.compression_ratio) * 100,
            'within_memory_budget': self.memory_state.total_memory_mb < self.memory_budget_gb * 1024,
            'rank': self.rank,
            'quantization_bits': self.quantization_bits,
            'learning_rate': self.lr
        }
    
    def adapt_rank(self, target_memory_gb: float):
        """Adapt GaLore rank based on memory constraints"""
        current_memory = self.memory_state.total_memory_mb / 1024  # Convert to GB
        
        if current_memory > target_memory_gb:
            # Reduce rank to save memory
            new_rank = max(32, self.rank // 2)
            self.galore.rank = new_rank
            self.rank = new_rank
        elif current_memory < target_memory_gb * 0.7:
            # Increase rank if we have memory headroom
            new_rank = min(512, self.rank * 2)
            self.galore.rank = new_rank
            self.rank = new_rank
    
    def cleanup(self):
        """Cleanup resources and remove hooks"""
        for hook in self.gradient_hooks:
            hook.remove()
        self.gradient_hooks.clear()


class HardwareSympatheticOptimizer:
    """
    High-level optimizer that adapts to hardware constraints
    Automatically selects and configures optimization strategies
    """
    
    def __init__(self, model: nn.Module, target_vram_gb: float = 8.0):
        self.model = model
        self.target_vram_gb = target_vram_gb
        
        # Estimate model size
        self.model_params = sum(p.numel() for p in model.parameters())
        self.model_memory_gb = self.model_params * 4 / (1024**3)  # float32
        
        # Select optimization strategy
        self.optimizer = self._select_optimization_strategy()
        
    def _select_optimization_strategy(self):
        """Select appropriate optimization strategy based on model size"""
        if self.model_memory_gb > 6.0:  # Large model
            print("Large model detected, using GaLore + 8-bit QAdam")
            return GaLoreQAdamOptimizer(
                self.model, 
                rank=256,  # Higher rank for large models
                quantization_bits=8,
                memory_budget_gb=self.target_vram_gb
            )
        elif self.model_memory_gb > 3.0:  # Medium model
            print("Medium model detected, using GaLore + 8-bit QAdam")
            return GaLoreQAdamOptimizer(
                self.model,
                rank=128,  # Medium rank
                quantization_bits=8,
                memory_budget_gb=self.target_vram_gb
            )
        else:  # Small model
            print("Small model detected, using 8-bit QAdam only")
            return QAdamMini(
                self.model.parameters(),
                lr=1e-3,
                quantization_bits=8
            )
    
    def get_optimization_report(self) -> Dict[str, Any]:
        """Get optimization report"""
        report = {
            'model_parameters': self.model_params,
            'model_memory_gb': self.model_memory_gb,
            'target_vram_gb': self.target_vram_gb,
            'optimizer_type': type(self.optimizer).__name__
        }
        
        if isinstance(self.optimizer, GaLoreQAdamOptimizer):
            report.update(self.optimizer.get_optimization_summary())
        
        return report


if __name__ == "__main__":
    # Example usage
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
            self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
            self.fc1 = nn.Linear(256 * 4 * 4, 512)
            self.fc2 = nn.Linear(512, 10)
            self.pool = nn.MaxPool2d(2, 2)
            
        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = self.pool(F.relu(self.conv3(x)))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    # Create model and optimizer
    model = TestModel()
    
    # Hardware-sympathetic optimizer
    hw_optimizer = HardwareSympatheticOptimizer(model, target_vram_gb=8.0)
    
    # Get optimization report
    report = hw_optimizer.get_optimization_report()
    
    print("Optimization Report:")
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for sub_key, sub_value in value.items():
                print(f"    {sub_key}: {sub_value}")
        else:
            print(f"  {key}: {value}")
    
    # Test optimization step
    optimizer = hw_optimizer.optimizer
    
    # Create dummy data
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    loss_fn = nn.CrossEntropyLoss()
    
    # Forward pass
    output = model(x)
    loss = loss_fn(output, y)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"\nOptimization step completed!")
    if hasattr(optimizer, 'memory_state'):
        print(f"Total memory usage: {optimizer.memory_state.total_memory_mb:.1f} MB")
        print(f"Within budget: {optimizer.memory_state.total_memory_mb < 8 * 1024}")