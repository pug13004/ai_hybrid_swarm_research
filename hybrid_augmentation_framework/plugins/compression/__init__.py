"""
Model compression techniques for efficient inference.

Implements pruning, quantization, and other compression methods
to reduce model size and improve inference speed.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple, Union
import copy
import numpy as np
from pathlib import Path

try:
    import torch.quantization as quant
    QUANTIZATION_AVAILABLE = True
except ImportError:
    QUANTIZATION_AVAILABLE = False

try:
    import torch.nn.utils.prune as prune
    PRUNING_AVAILABLE = True
except ImportError:
    PRUNING_AVAILABLE = False


class PruningEngine:
    """
    Model pruning engine for reducing parameter count.
    
    Implements various pruning strategies including magnitude pruning,
    structured pruning, and gradual pruning schedules.
    """
    
    def __init__(
        self,
        model: nn.Module,
        sparsity: float = 0.3,
        method: str = 'global',
        structured: bool = False,
        gradual: bool = True,
        fine_tune_epochs: int = 10,
        device: Optional[str] = None
    ):
        """
        Initialize pruning engine.
        
        Args:
            model: Model to prune
            sparsity: Target sparsity ratio (0.0 to 1.0)
            method: Pruning method ('global', 'local', 'layerwise')
            structured: Whether to use structured pruning
            gradual: Whether to use gradual pruning
            fine_tune_epochs: Number of epochs for fine-tuning
            device: Device to use
        """
        if not PRUNING_AVAILABLE:
            raise ImportError("PyTorch pruning utilities not available")
        
        self.model = model
        self.sparsity = sparsity
        self.method = method
        self.structured = structured
        self.gradual = gradual
        self.fine_tune_epochs = fine_tune_epochs
        self.device = device or next(model.parameters()).device
        
        # Pruning state
        self.pruned = False
        self.original_state = None
        self.pruning_masks = {}
        
        # Identify layers to prune
        self.prunable_layers = self._identify_prunable_layers()
    
    def _identify_prunable_layers(self) -> List[Tuple[str, nn.Module]]:
        """Identify layers that can be pruned."""
        layers = []
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                layers.append((name, module))
        
        return layers
    
    def apply_pruning(self) -> Dict[str, float]:
        """
        Apply pruning to the model.
        
        Returns:
            Dictionary with pruning statistics
        """
        if self.pruned:
            print("Model already pruned")
            return {}
        
        # Store original state
        self.original_state = copy.deepcopy(self.model.state_dict())
        
        if self.gradual:
            return self._gradual_pruning()
        else:
            return self._one_shot_pruning()
    
    def _one_shot_pruning(self) -> Dict[str, float]:
        """Apply one-shot pruning."""
        stats = {}
        
        if self.method == 'global':
            stats = self._global_magnitude_pruning()
        elif self.method == 'local':
            stats = self._local_magnitude_pruning()
        elif self.method == 'layerwise':
            stats = self._layerwise_pruning()
        else:
            raise ValueError(f"Unknown pruning method: {self.method}")
        
        self.pruned = True
        print(f"One-shot pruning completed: {stats}")
        return stats
    
    def _gradual_pruning(self) -> Dict[str, float]:
        """Apply gradual pruning over epochs."""
        stats = {}
        
        # Create pruning schedule
        steps = self.fine_tune_epochs
        start_sparsity = 0.0
        end_sparsity = self.sparsity
        
        for step in range(steps):
            current_sparsity = start_sparsity + (end_sparsity - start_sparsity) * (step / steps)
            
            if self.method == 'global':
                stats = self._global_magnitude_pruning(current_sparsity)
            else:
                stats = self._local_magnitude_pruning(current_sparsity)
            
            print(f"Step {step + 1}/{steps}: Sparsity = {current_sparsity:.3f}")
        
        self.pruned = True
        print(f"Gradual pruning completed: {stats}")
        return stats
    
    def _global_magnitude_pruning(self, sparsity: Optional[float] = None) -> Dict[str, float]:
        """Apply global magnitude-based pruning."""
        target_sparsity = sparsity or self.sparsity
        
        # Collect all parameters
        all_weights = []
        for _, module in self.prunable_layers:
            all_weights.append(module.weight.data.flatten())
        
        all_weights = torch.cat(all_weights)
        
        # Calculate threshold
        k = int(len(all_weights) * target_sparsity)
        if k > 0:
            threshold = torch.kthvalue(all_weights.abs(), k).values.item()
        else:
            threshold = 0.0
        
        # Apply pruning mask
        total_params = 0
        pruned_params = 0
        
        for name, module in self.prunable_layers:
            weight = module.weight.data
            mask = weight.abs() > threshold
            
            # Store mask
            self.pruning_masks[name] = mask
            
            # Apply pruning
            module.weight.data *= mask.float()
            
            # Count statistics
            total_params += weight.numel()
            pruned_params += (mask == 0).sum().item()
        
        actual_sparsity = pruned_params / total_params
        
        return {
            'target_sparsity': target_sparsity,
            'actual_sparsity': actual_sparsity,
            'total_params': total_params,
            'pruned_params': pruned_params
        }
    
    def _local_magnitude_pruning(self, sparsity: Optional[float] = None) -> Dict[str, float]:
        """Apply local magnitude-based pruning."""
        target_sparsity = sparsity or self.sparsity
        
        total_params = 0
        pruned_params = 0
        
        for name, module in self.prunable_layers:
            weight = module.weight.data
            
            # Calculate layer-specific threshold
            k = int(weight.numel() * target_sparsity)
            if k > 0:
                threshold = torch.kthvalue(weight.abs().flatten(), k).values.item()
            else:
                threshold = 0.0
            
            # Apply mask
            mask = weight.abs() > threshold
            self.pruning_masks[name] = mask
            module.weight.data *= mask.float()
            
            # Count statistics
            total_params += weight.numel()
            pruned_params += (mask == 0).sum().item()
        
        actual_sparsity = pruned_params / total_params
        
        return {
            'target_sparsity': target_sparsity,
            'actual_sparsity': actual_sparsity,
            'total_params': total_params,
            'pruned_params': pruned_params
        }
    
    def _layerwise_pruning(self) -> Dict[str, float]:
        """Apply layer-wise pruning with different sparsities."""
        # Different sparsities for different layer types
        layer_sparsities = {
            'conv': self.sparsity * 0.5,  # Less pruning for conv layers
            'linear': self.sparsity * 1.2  # More pruning for linear layers
        }
        
        total_params = 0
        pruned_params = 0
        
        for name, module in self.prunable_layers:
            weight = module.weight.data
            
            # Determine layer type and sparsity
            if isinstance(module, nn.Conv2d):
                target_sparsity = layer_sparsities['conv']
            elif isinstance(module, nn.Linear):
                target_sparsity = layer_sparsities['linear']
            else:
                target_sparsity = self.sparsity
            
            # Calculate threshold
            k = int(weight.numel() * target_sparsity)
            if k > 0:
                threshold = torch.kthvalue(weight.abs().flatten(), k).values.item()
            else:
                threshold = 0.0
            
            # Apply mask
            mask = weight.abs() > threshold
            self.pruning_masks[name] = mask
            module.weight.data *= mask.float()
            
            # Count statistics
            total_params += weight.numel()
            pruned_params += (mask == 0).sum().item()
        
        actual_sparsity = pruned_params / total_params
        
        return {
            'target_sparsity': self.sparsity,
            'actual_sparsity': actual_sparsity,
            'total_params': total_params,
            'pruned_params': pruned_params
        }
    
    def get_compression_ratio(self) -> float:
        """Calculate compression ratio."""
        if not self.pruned:
            return 1.0
        
        original_size = sum(p.numel() for p in self.original_state.values())
        current_size = sum(p.numel() for p in self.model.parameters())
        
        return original_size / current_size
    
    def save_pruned_model(self, path: str):
        """Save pruned model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'pruning_masks': self.pruning_masks,
            'sparsity': self.sparsity,
            'method': self.method
        }, path)
    
    def restore_original(self):
        """Restore original unpruned model."""
        if self.original_state is not None:
            self.model.load_state_dict(self.original_state)
            self.pruned = False
            print("Original model restored")


class QuantizationEngine:
    """
    Model quantization engine for reducing precision.
    
    Implements various quantization strategies including post-training
    quantization and quantization-aware training.
    """
    
    def __init__(
        self,
        model: nn.Module,
        quantization_type: str = 'static',
        calibration_samples: int = 100,
        device: Optional[str] = None
    ):
        """
        Initialize quantization engine.
        
        Args:
            model: Model to quantize
            quantization_type: Type of quantization ('static', 'dynamic', 'qat')
            calibration_samples: Number of samples for calibration
            device: Device to use
        """
        if not QUANTIZATION_AVAILABLE:
            raise ImportError("PyTorch quantization not available")
        
        self.model = model
        self.quantization_type = quantization_type
        self.calibration_samples = calibration_samples
        self.device = device or next(model.parameters()).device
        
        self.quantized = False
        self.original_model = copy.deepcopy(model)
    
    def calibrate(self, calibration_loader):
        """
        Calibrate model for static quantization.
        
        Args:
            calibration_loader: Data loader for calibration samples
        """
        if self.quantization_type != 'static':
            return
        
        # Prepare model for quantization
        self.model.eval()
        self.model.qconfig = quant.get_default_qconfig('fbgemm')
        quant.prepare(self.model, inplace=True)
        
        # Calibrate with sample data
        with torch.no_grad():
            for i, (data, _) in enumerate(calibration_loader):
                if i >= self.calibration_samples:
                    break
                data = data.to(self.device)
                self.model(data)
        
        # Convert to quantized model
        quant.convert(self.model, inplace=True)
        self.quantized = True
        print("Model quantized to INT8")
    
    def apply_dynamic_quantization(self) -> nn.Module:
        """Apply dynamic quantization."""
        if self.quantization_type != 'dynamic':
            raise ValueError("Model not configured for dynamic quantization")
        
        # Apply dynamic quantization to linear layers
        quantized_model = quant.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8
        )
        
        self.model = quantized_model
        self.quantized = True
        print("Model dynamically quantized")
        
        return quantized_model
    
    def apply_qat(self, train_loader, optimizer, epochs: int = 5):
        """
        Apply quantization-aware training.
        
        Args:
            train_loader: Training data loader
            optimizer: Optimizer for QAT
            epochs: Number of epochs for QAT
        """
        if self.quantization_type != 'qat':
            raise ValueError("Model not configured for QAT")
        
        # Prepare model for QAT
        self.model.train()
        self.model.qconfig = quant.get_default_qat_qconfig('fbgemm')
        quant.prepare_qat(self.model, inplace=True)
        
        # Training loop
        for epoch in range(epochs):
            print(f"QAT Epoch {epoch + 1}/{epochs}")
            
            for data, targets in train_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(data)
                
                # Simple loss (you should use your actual loss function)
                loss = nn.CrossEntropyLoss()(outputs, targets)
                loss.backward()
                optimizer.step()
        
        # Convert to quantized model
        self.model.eval()
        quant.convert(self.model, inplace=True)
        self.quantized = True
        print("QAT completed and model quantized")
    
    def get_model_size(self) -> Dict[str, float]:
        """Get model size information."""
        if self.quantized:
            # Size of quantized model
            quantized_size = 0
            for param in self.model.parameters():
                if param.dtype == torch.qint8:
                    quantized_size += param.numel() * 1  # 1 byte per qint8
                else:
                    quantized_size += param.numel() * param.element_size()
            
            original_size = sum(p.numel() * 4 for p in self.original_model.parameters())  # 4 bytes per float32
            
            return {
                'original_size_mb': original_size / (1024 ** 2),
                'quantized_size_mb': quantized_size / (1024 ** 2),
                'compression_ratio': original_size / quantized_size,
                'space_savings_mb': (original_size - quantized_size) / (1024 ** 2)
            }
        else:
            size = sum(p.numel() * p.element_size() for p in self.model.parameters())
            return {
                'size_mb': size / (1024 ** 2)
            }
    
    def compare_accuracy(self, test_loader, original_accuracy: float) -> Dict[str, float]:
        """
        Compare accuracy between original and quantized models.
        
        Args:
            test_loader: Test data loader
            original_accuracy: Accuracy of original model
            
        Returns:
            Accuracy comparison
        """
        if not self.quantized:
            return {'error': 'Model not quantized'}
        
        # Test quantized model
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        quantized_accuracy = 100.0 * correct / total
        accuracy_drop = original_accuracy - quantized_accuracy
        
        return {
            'original_accuracy': original_accuracy,
            'quantized_accuracy': quantized_accuracy,
            'accuracy_drop': accuracy_drop,
            'accuracy_drop_percentage': (accuracy_drop / original_accuracy) * 100
        }
    
    def save_quantized_model(self, path: str):
        """Save quantized model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'quantization_type': self.quantization_type,
            'calibration_samples': self.calibration_samples
        }, path)
    
    def restore_original(self):
        """Restore original unquantized model."""
        self.model = copy.deepcopy(self.original_model)
        self.quantized = False
        print("Original model restored")


def create_pruning_engine(
    model: nn.Module,
    sparsity: float = 0.3,
    method: str = 'global',
    **kwargs
) -> PruningEngine:
    """Factory function to create pruning engines."""
    return PruningEngine(model, sparsity, method, **kwargs)


def create_quantization_engine(
    model: nn.Module,
    quantization_type: str = 'static',
    **kwargs
) -> QuantizationEngine:
    """Factory function to create quantization engines."""
    return QuantizationEngine(model, quantization_type, **kwargs)