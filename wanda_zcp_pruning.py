"""
Activation-Aware Pruning with Wanda (Weights AND Activations) + Zero-Cost Proxies (ZCPs)
Advanced compression module addressing RQ2: Information-Theoretic Compression and Calibration
Implements ensemble zero-cost proxies to predict test accuracy without full validation cycles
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
class PruningState:
    """State tracking for pruning process"""
    layer_sparsity: Dict[str, float]
    global_sparsity: float
    accuracy_estimate: float
    compression_ratio: float
    flops_reduction: float
    memory_reduction: float
    pruning_method: str
    iteration: int


@dataclass
class ZCPResult:
    """Zero-Cost Proxy evaluation result"""
    score: float
    confidence: float
    method: str
    details: Dict[str, Any]


class ZeroCostProxies:
    """
    Ensemble of Zero-Cost Proxies for performance estimation
    Mitigates negative correlation seen in single-metric proxies
    """
    
    def __init__(self, methods: List[str] = None):
        if methods is None:
            methods = ['grasp', 'snip', 'fisher', 'synflow', 'jacob_cov', 'grad_norm']
        self.methods = methods
        self.weights = {method: 1.0 for method in methods}
        
    def evaluate_model(self, model: nn.Module, loss_fn: Callable,
                      data_batch: torch.Tensor, target_batch: torch.Tensor) -> ZCPResult:
        """Evaluate model using ensemble of zero-cost proxies"""
        model.eval()
        scores = {}
        confidences = {}
        
        # Compute each proxy
        for method in self.methods:
            if method == 'grasp':
                score, conf = self._compute_grasp(model, data_batch, target_batch)
            elif method == 'snip':
                score, conf = self._compute_snip(model, data_batch, target_batch)
            elif method == 'fisher':
                score, conf = self._compute_fisher(model, data_batch, target_batch)
            elif method == 'synflow':
                score, conf = self._compute_synflow(model)
            elif method == 'jacob_cov':
                score, conf = self._compute_jacob_cov(model, data_batch)
            elif method == 'grad_norm':
                score, conf = self._compute_grad_norm(model, data_batch, target_batch)
            else:
                continue
                
            scores[method] = score
            confidences[method] = conf
        
        # Ensemble scoring with adaptive weights
        ensemble_score = 0.0
        total_confidence = 0.0
        
        for method, score in scores.items():
            conf = confidences[method]
            weight = self.weights[method] * conf
            ensemble_score += weight * score
            total_confidence += weight
        
        if total_confidence > 0:
            ensemble_score /= total_confidence
            total_confidence = min(total_confidence, 1.0)
        
        return ZCPResult(
            score=ensemble_score,
            confidence=total_confidence,
            details={'individual_scores': scores, 'confidences': confidences}
        )
    
    def _compute_grasp(self, model: nn.Module, data: torch.Tensor, 
                      target: torch.Tensor) -> Tuple[float, float]:
        """Gradient Signal Preservation"""
        model.train()
        
        # Forward pass
        output = model(data)
        loss = F.cross_entropy(output, target)
        
        # Compute gradients
        model.zero_grad()
        loss.backward()
        
        # Compute GRASP score
        grasp_score = 0.0
        total_params = 0
        
        for param in model.parameters():
            if param.grad is not None:
                grasp_score += (param.data.abs() * param.grad.abs()).sum().item()
                total_params += param.numel()
        
        grasp_score /= total_params if total_params > 0 else 1.0
        confidence = 0.8  # High confidence for gradient-based methods
        
        return grasp_score, confidence
    
    def _compute_snip(self, model: nn.Module, data: torch.Tensor, 
                     target: torch.Tensor) -> Tuple[float, float]:
        """Single-shot Network Pruning"""
        model.train()
        
        # Forward pass
        output = model(data)
        loss = F.cross_entropy(output, target)
        
        # Compute gradients
        model.zero_grad()
        loss.backward()
        
        # Compute SNIP score
        snip_score = 0.0
        total_params = 0
        
        for param in model.parameters():
            if param.grad is not None:
                snip_score += (param.grad * param.data).abs().sum().item()
                total_params += param.numel()
        
        snip_score /= total_params if total_params > 0 else 1.0
        confidence = 0.75
        
        return snip_score, confidence
    
    def _compute_fisher(self, model: nn.Module, data: torch.Tensor, 
                       target: torch.Tensor) -> Tuple[float, float]:
        """Fisher Information"""
        model.train()
        
        # Forward pass
        output = model(data)
        probs = F.softmax(output, dim=1)
        log_probs = F.log_softmax(output, dim=1)
        
        # Compute Fisher information
        fisher_score = 0.0
        total_params = 0
        
        # Use diagonal approximation
        for i in range(data.size(0)):
            model.zero_grad()
            loss_i = -log_probs[i, target[i]]
            loss_i.backward(retain_graph=True)
            
            for param in model.parameters():
                if param.grad is not None:
                    fisher_score += (param.grad ** 2).sum().item()
                    total_params += param.numel()
        
        fisher_score /= total_params if total_params > 0 else 1.0
        confidence = 0.7
        
        return fisher_score, confidence
    
    def _compute_synflow(self, model: nn.Module) -> Tuple[float, float]:
        """Synaptic Flow"""
        model.eval()
        
        # Create dummy input of ones
        device = next(model.parameters()).device
        dummy_input = torch.ones(1, 3, 32, 32, device=device)  # Adjust size as needed
        
        # Modify ReLU to prevent zero outputs
        hooks = []
        for module in model.modules():
            if isinstance(module, nn.ReLU):
                hooks.append(module.register_forward_hook(
                    lambda m, inp, out: out.clamp_(min=1e-8)
                ))
        
        # Forward pass
        output = model(dummy_input)
        
        # Compute SynFlow score
        synflow_score = 0.0
        
        # Sum of absolute weights * sum of absolute activations
        for param in model.parameters():
            synflow_score += param.abs().sum().item()
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        confidence = 0.65
        return synflow_score, confidence
    
    def _compute_jacob_cov(self, model: nn.Module, data: torch.Tensor) -> Tuple[float, float]:
        """Jacobian Covariance"""
        model.train()
        
        # Forward pass
        output = model(data)
        
        # Compute Jacobian
        jacobian = []
        for i in range(output.size(1)):  # For each output dimension
            model.zero_grad()
            grad_output = torch.zeros_like(output)
            grad_output[:, i] = 1.0
            
            # Compute gradient w.r.t. input
            input_grad = torch.autograd.grad(
                output[:, i].sum(), data, retain_graph=True, create_graph=False
            )[0]
            
            jacobian.append(input_grad.flatten().detach())
        
        # Stack Jacobian rows
        J = torch.stack(jacobian)  # Shape: (output_dim, input_dim)
        
        # Compute covariance
        J_centered = J - J.mean(dim=1, keepdim=True)
        cov_matrix = torch.matmul(J_centered, J_centered.t()) / (data.numel() - 1)
        
        # Compute condition number as quality measure
        eigenvalues = torch.linalg.eigvals(cov_matrix).abs()
        condition_number = eigenvalues.max() / (eigenvalues.min() + 1e-8)
        
        # Lower condition number is better (more stable)
        jacob_cov_score = 1.0 / (1.0 + math.log10(condition_number + 1e-8))
        confidence = 0.6
        
        return jacob_cov_score, confidence
    
    def _compute_grad_norm(self, model: nn.Module, data: torch.Tensor, 
                          target: torch.Tensor) -> Tuple[float, float]:
        """Gradient Norm"""
        model.train()
        
        # Forward pass
        output = model(data)
        loss = F.cross_entropy(output, target)
        
        # Compute gradients
        model.zero_grad()
        loss.backward()
        
        # Compute total gradient norm
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        
        total_norm = total_norm ** 0.5
        
        # Normalize by number of parameters
        total_params = sum(p.numel() for p in model.parameters())
        grad_norm_score = total_norm / math.sqrt(total_params) if total_params > 0 else 0.0
        
        confidence = 0.5
        return grad_norm_score, confidence


class WandaPruning:
    """
    Wanda (Weights AND Activations) pruning implementation
    Activation-aware pruning based on magnitude of weights * activations
    """
    
    def __init__(self, sparsity_schedule: Callable = None):
        if sparsity_schedule is None:
            def default_schedule(epoch, total_epochs):
                # Gradual sparsity increase
                progress = epoch / total_epochs
                if progress < 0.3:
                    return 0.1
                elif progress < 0.6:
                    return 0.5
                elif progress < 0.8:
                    return 0.7
                else:
                    return 0.9
            sparsity_schedule = default_schedule
        
        self.sparsity_schedule = sparsity_schedule
        self.activation_stats = {}
        
    def compute_importance_scores(self, model: nn.Module, 
                                 data_loader: torch.utils.data.DataLoader,
                                 num_batches: int = 10) -> Dict[str, torch.Tensor]:
        """Compute Wanda importance scores (weight * activation magnitude)"""
        model.eval()
        
        # Initialize activation collectors
        activation_collectors = {}
        hooks = []
        
        def get_activation(name):
            def hook(module, input, output):
                activation_collectors[name] = output.detach()
            return hook
        
        # Register hooks for relevant layers
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                hooks.append(module.register_forward_hook(get_activation(name)))
        
        # Collect activation statistics
        activation_magnitudes = defaultdict(list)
        batch_count = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                if batch_idx >= num_batches:
                    break
                
                if isinstance(batch, (list, tuple)):
                    inputs, _ = batch
                else:
                    inputs = batch
                
                _ = model(inputs)
                
                # Record activation magnitudes
                for name, activations in activation_collectors.items():
                    if activations.dim() > 2:
                        # For conv layers: average over spatial dimensions
                        act_mag = activations.abs().mean(dim=[2, 3])
                    else:
                        # For linear layers: use as is
                        act_mag = activations.abs()
                    
                    activation_magnitudes[name].append(act_mag)
                
                batch_count += 1
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Compute average activation magnitudes
        avg_activation_magnitudes = {}
        for name, act_mags in activation_magnitudes.items():
            if act_mags:
                avg_act = torch.stack(act_mags).mean(dim=0)
                avg_activation_magnitudes[name] = avg_act
        
        # Compute Wanda importance scores
        importance_scores = {}
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                weights = module.weight.data
                activation_mag = avg_activation_magnitudes.get(name, None)
                
                if activation_mag is not None:
                    # Wanda score: |W| * activation magnitude
                    if activation_mag.dim() == 2:  # Linear layer
                        importance = weights.abs() * activation_mag.unsqueeze(-1)
                    else:  # Conv layer - needs careful broadcasting
                        importance = weights.abs()
                        # Average activation magnitude across output channels
                        act_avg = activation_mag.mean(dim=0)  # Shape: (in_channels,)
                        importance = importance * act_avg.view(1, -1, 1, 1)
                    
                    importance_scores[name] = importance
                else:
                    # Fallback to weight magnitude
                    importance_scores[name] = weights.abs()
        
        return importance_scores
    
    def prune_layer(self, module: nn.Module, importance_scores: torch.Tensor,
                   sparsity: float, structured: bool = False) -> torch.Tensor:
        """Prune layer based on importance scores"""
        if structured:
            return self._structured_prune(module, importance_scores, sparsity)
        else:
            return self._unstructured_prune(module, importance_scores, sparsity)
    
    def _unstructured_prune(self, module: nn.Module, importance_scores: torch.Tensor,
                           sparsity: float) -> torch.Tensor:
        """Unstructured pruning (individual weights)"""
        # Flatten importance scores
        flat_scores = importance_scores.flatten()
        
        # Compute threshold
        k = int(len(flat_scores) * sparsity)
        if k == 0:
            return torch.ones_like(module.weight.data)
        
        threshold = torch.topk(flat_scores, k, largest=False).values.max()
        
        # Create mask
        mask = importance_scores > threshold
        
        return mask.float()
    
    def _structured_prune(self, module: nn.Module, importance_scores: torch.Tensor,
                         sparsity: float) -> torch.Tensor:
        """Structured pruning (neurons/channels)"""
        if isinstance(module, nn.Linear):
            # Prune entire neurons (output units)
            neuron_importance = importance_scores.mean(dim=1)
            k = int(len(neuron_importance) * sparsity)
            
            if k == 0:
                return torch.ones_like(module.weight.data)
            
            threshold = torch.topk(neuron_importance, k, largest=False).values.max()
            mask = (neuron_importance > threshold).float()
            
            # Broadcast mask to weight shape
            return mask.unsqueeze(1)
            
        elif isinstance(module, nn.Conv2d):
            # Prune entire channels
            channel_importance = importance_scores.mean(dim=[1, 2, 3])  # Global avg over output channels
            k = int(len(channel_importance) * sparsity)
            
            if k == 0:
                return torch.ones_like(module.weight.data)
            
            threshold = torch.topk(channel_importance, k, largest=False).values.max()
            mask = (channel_importance > threshold).float()
            
            # Broadcast mask to weight shape
            return mask.view(-1, 1, 1, 1)
        
        return torch.ones_like(module.weight.data)


class AdaptiveCompressionEngine:
    """
    Adaptive compression engine combining Wanda pruning with ZCP ensemble
    Dynamically adjusts pruning strategy based on performance feedback
    """
    
    def __init__(self, model: nn.Module, target_sparsity: float = 0.8,
                 zcp_methods: List[str] = None):
        self.model = model
        self.target_sparsity = target_sparsity
        self.original_model = copy.deepcopy(model)
        
        self.wanda_pruner = WandaPruning()
        self.zcp_ensemble = ZeroCostProxies(zcp_methods)
        
        self.pruning_history = []
        self.best_score = -float('inf')
        self.best_sparsity = 0.0
        
    def compress_iteratively(self, data_loader: torch.utils.data.DataLoader,
                           validation_data: torch.utils.data.DataLoader = None,
                           max_iterations: int = 20) -> PruningState:
        """Iteratively compress model with adaptive strategy"""
        current_sparsity = 0.0
        current_model = copy.deepcopy(self.model)
        
        for iteration in range(max_iterations):
            # Compute next sparsity level
            if iteration == 0:
                next_sparsity = 0.1  # Start gentle
            else:
                # Adaptive step based on performance feedback
                next_sparsity = self._compute_next_sparsity(current_sparsity, iteration, max_iterations)
            
            if next_sparsity > self.target_sparsity:
                next_sparsity = self.target_sparsity
            
            # Apply pruning
            pruned_model, layer_sparsities = self._prune_model(
                current_model, data_loader, next_sparsity
            )
            
            # Evaluate with ZCP ensemble
            if validation_data:
                data_batch, target_batch = next(iter(validation_data))
                zcp_result = self.zcp_ensemble.evaluate_model(
                    pruned_model, F.cross_entropy, data_batch, target_batch
                )
            else:
                # Use first batch from data_loader
                data_batch, target_batch = next(iter(data_loader))
                zcp_result = self.zcp_ensemble.evaluate_model(
                    pruned_model, F.cross_entropy, data_batch, target_batch
                )
            
            # Compute compression metrics
            compression_metrics = self._compute_compression_metrics(
                self.original_model, pruned_model, layer_sparsities
            )
            
            # Create pruning state
            pruning_state = PruningState(
                layer_sparsity=layer_sparsities,
                global_sparsity=next_sparsity,
                accuracy_estimate=zcp_result.score,
                compression_ratio=compression_metrics['compression_ratio'],
                flops_reduction=compression_metrics['flops_reduction'],
                memory_reduction=compression_metrics['memory_reduction'],
                pruning_method='wanda+zcp',
                iteration=iteration
            )
            
            self.pruning_history.append(pruning_state)
            
            # Update best configuration
            if zcp_result.score > self.best_score:
                self.best_score = zcp_result.score
                self.best_sparsity = next_sparsity
                self.model = copy.deepcopy(pruned_model)
            
            # Check if we should continue
            if zcp_result.confidence < 0.3:  # Low confidence in performance estimate
                break
            
            current_model = pruned_model
            current_sparsity = next_sparsity
        
        return pruning_state
    
    def _compute_next_sparsity(self, current_sparsity: float, iteration: int, 
                              max_iterations: int) -> float:
        """Compute next sparsity level based on performance feedback"""
        # Base schedule
        base_progress = (iteration + 1) / max_iterations
        base_sparsity = self.target_sparsity * base_progress
        
        # Adjust based on recent performance
        if len(self.pruning_history) >= 2:
            recent_scores = [h.accuracy_estimate for h in self.pruning_history[-2:]]
            score_change = recent_scores[-1] - recent_scores[0]
            
            if score_change < -0.05:  # Significant performance drop
                # Reduce sparsity increase rate
                adjustment = 0.7
            elif score_change > 0.02:  # Performance improvement
                # Increase sparsity increase rate
                adjustment = 1.3
            else:
                # Normal progression
                adjustment = 1.0
        else:
            adjustment = 1.0
        
        return min(base_sparsity * adjustment, self.target_sparsity)
    
    def _prune_model(self, model: nn.Module, data_loader: torch.utils.data.DataLoader,
                    target_sparsity: float) -> Tuple[nn.Module, Dict[str, float]]:
        """Prune model to target sparsity using Wanda"""
        # Compute importance scores
        importance_scores = self.wanda_pruner.compute_importance_scores(
            model, data_loader, num_batches=5
        )
        
        # Create pruned model copy
        pruned_model = copy.deepcopy(model)
        layer_sparsities = {}
        
        # Apply pruning layer by layer
        for name, module in pruned_model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                if name in importance_scores:
                    # Layer-specific sparsity based on importance distribution
                    scores = importance_scores[name]
                    layer_target_sparsity = self._compute_layer_sparsity(
                        scores, target_sparsity
                    )
                    
                    # Apply pruning
                    mask = self.wanda_pruner.prune_layer(
                        module, scores, layer_target_sparsity, structured=False
                    )
                    
                    # Apply mask
                    module.weight.data *= mask
                    
                    layer_sparsities[name] = layer_target_sparsity
        
        return pruned_model, layer_sparsities
    
    def _compute_layer_sparsity(self, importance_scores: torch.Tensor, 
                              global_sparsity: float) -> float:
        """Compute layer-specific sparsity based on importance distribution"""
        # Adaptive sparsity: less important layers get higher sparsity
        score_mean = importance_scores.mean()
        score_std = importance_scores.std()
        
        # Normalize importance
        if score_std > 0:
            normalized_importance = (score_mean - importance_scores.mean()) / score_std
        else:
            normalized_importance = 0.0
        
        # Map importance to sparsity adjustment
        # Higher importance -> lower sparsity
        sparsity_adjustment = 1.0 - torch.sigmoid(normalized_importance).item()
        
        # Compute final layer sparsity
        layer_sparsity = global_sparsity * (0.5 + 0.5 * sparsity_adjustment)
        
        return max(0.0, min(1.0, layer_sparsity))
    
    def _compute_compression_metrics(self, original_model: nn.Module, 
                                   pruned_model: nn.Module, 
                                   layer_sparsities: Dict[str, float]) -> Dict[str, float]:
        """Compute compression metrics"""
        # Compute parameter counts
        original_params = sum(p.numel() for p in original_model.parameters())
        pruned_params = sum(p.numel() for p in pruned_model.parameters())
        
        # Compute FLOPs (approximate)
        original_flops = self._estimate_flops(original_model)
        pruned_flops = self._estimate_flops(pruned_model)
        
        # Compute memory usage
        original_memory = sum(p.numel() * p.element_size() for p in original_model.parameters())
        pruned_memory = sum(p.numel() * p.element_size() for p in pruned_model.parameters())
        
        return {
            'compression_ratio': original_params / max(pruned_params, 1),
            'flops_reduction': 1.0 - (pruned_flops / max(original_flops, 1)),
            'memory_reduction': 1.0 - (pruned_memory / max(original_memory, 1)),
            'params_original': original_params,
            'params_pruned': pruned_params,
            'flops_original': original_flops,
            'flops_pruned': pruned_flops
        }
    
    def _estimate_flops(self, model: nn.Module) -> float:
        """Estimate FLOPs for model (simplified)"""
        total_flops = 0.0
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Conv2d: output_channels * output_height * output_width * kernel_size^2 * input_channels
                # Simplified estimate assuming input size 32x32
                output_size = 32 // (2 ** len([m for m in model.modules() if isinstance(m, nn.MaxPool2d)]))
                output_size = max(output_size, 1)
                
                flops = (
                    module.out_channels * 
                    output_size * output_size * 
                    module.kernel_size[0] * module.kernel_size[1] * 
                    module.in_channels
                )
                total_flops += flops
                
            elif isinstance(module, nn.Linear):
                # Linear: output_features * input_features
                flops = module.out_features * module.in_features
                total_flops += flops
        
        return total_flops
    
    def get_best_model(self) -> nn.Module:
        """Get the best compressed model found during iteration"""
        return copy.deepcopy(self.model)
    
    def get_pruning_summary(self) -> Dict[str, Any]:
        """Get comprehensive pruning summary"""
        if not self.pruning_history:
            return {}
        
        best_state = max(self.pruning_history, key=lambda x: x.accuracy_estimate)
        
        return {
            'target_sparsity': self.target_sparsity,
            'best_sparsity': self.best_sparsity,
            'best_score': self.best_score,
            'total_iterations': len(self.pruning_history),
            'final_compression_ratio': best_state.compression_ratio,
            'final_flops_reduction': best_state.flops_reduction,
            'final_memory_reduction': best_state.memory_reduction,
            'sparsity_by_layer': best_state.layer_sparsity
        }


if __name__ == "__main__":
    # Example usage
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.fc1 = nn.Linear(64 * 8 * 8, 128)
            self.fc2 = nn.Linear(128, 10)
            self.pool = nn.MaxPool2d(2, 2)
            
        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    model = TestModel()
    
    # Create dummy data loader
    dummy_data = torch.randn(32, 3, 32, 32)
    dummy_labels = torch.randint(0, 10, (32,))
    dataset = torch.utils.data.TensorDataset(dummy_data, dummy_labels)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=16)
    
    # Initialize compression engine
    compression_engine = AdaptiveCompressionEngine(model, target_sparsity=0.7)
    
    # Compress model
    pruning_state = compression_engine.compress_iteratively(data_loader, max_iterations=10)
    
    print(f"Pruning completed!")
    print(f"Best sparsity: {compression_engine.best_sparsity:.3f}")
    print(f"Best score: {compression_engine.best_score:.4f}")
    print(f"Compression ratio: {pruning_state.compression_ratio:.2f}x")
    print(f"FLOPs reduction: {pruning_state.flops_reduction:.1%}")
    print(f"Memory reduction: {pruning_state.memory_reduction:.1%}")