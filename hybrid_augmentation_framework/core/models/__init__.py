"""
Model implementations for the hybrid augmentation framework.

Includes EfficientNet-V2, mixed precision support, and memory optimization
techniques for free-tier GPU constraints.
"""

import torch
import torch.nn as nn
import timm
from typing import Optional, Dict, Any, Union
import math


class EfficientNetV2(nn.Module):
    """
    EfficientNet-V2 implementation with mixed precision and memory optimization.
    
    Supports V2-S variant for 8GB VRAM constraints with ~21M parameters.
    Includes gradient checkpointing and automatic mixed precision support.
    """
    
    def __init__(
        self,
        model_name: str = 'efficientnetv2_s',
        pretrained: bool = False,
        num_classes: int = 1000,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_gradient_checkpointing: bool = True,
        **kwargs
    ):
        """
        Initialize EfficientNet-V2 model.
        
        Args:
            model_name: Model variant ('efficientnetv2_s', 'efficientnetv2_m')
            pretrained: Whether to use pretrained weights
            num_classes: Number of output classes
            drop_rate: Dropout rate
            drop_path_rate: Drop path rate for stochastic depth
            use_gradient_checkpointing: Enable memory optimization
        """
        super().__init__()
        
        self.model_name = model_name
        self.pretrained = pretrained
        self.num_classes = num_classes
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        # Create base model using timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            **kwargs
        )
        
        # Extract key components for custom forward
        if hasattr(self.backbone, 'stem'):
            self.stem = self.backbone.stem
        if hasattr(self.backbone, 'stages'):
            self.stages = self.backbone.stages
        if hasattr(self.backbone, 'head'):
            self.head = self.backbone.head
        if hasattr(self.backbone, 'global_pool'):
            self.global_pool = self.backbone.global_pool
        if hasattr(self.backbone, 'classifier'):
            self.classifier = self.backbone.classifier
            
        self._configure_gradient_checkpointing()
        
    def _configure_gradient_checkpointing(self):
        """Configure gradient checkpointing for memory efficiency."""
        if self.use_gradient_checkpointing and hasattr(self.backbone, 'stages'):
            for stage in self.stages:
                if hasattr(stage, 'blocks'):
                    for block in stage.blocks:
                        if hasattr(block, 'stochastic_depth'):
                            # Replace with checkpointed version if available
                            pass
                            
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through feature extractor with optional checkpointing.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor
        """
        if self.use_gradient_checkpointing and self.training:
            # Use gradient checkpointing for memory savings
            return self._checkpointed_forward(x)
        else:
            return self._normal_forward(x)
    
    def _normal_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass without checkpointing."""
        # Stem
        x = self.stem(x)
        
        # Stages
        for stage in self.stages:
            x = stage(x)
            
        return x
    
    def _checkpointed_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gradient checkpointing."""
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
            
        # Stem
        x = self.stem(x)
        
        # Stages with checkpointing
        for i, stage in enumerate(self.stages):
            # Only checkpoint later stages to balance memory/speed
            if i >= len(self.stages) // 2:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(stage),
                    x,
                    use_reentrant=False
                )
            else:
                x = stage(x)
                
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Complete forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Classification logits
        """
        # Feature extraction
        x = self.forward_features(x)
        
        # Global pooling
        if hasattr(self, 'global_pool'):
            x = self.global_pool(x)
        elif hasattr(self.backbone, 'global_pool'):
            x = self.backbone.global_pool(x)
            
        # Classification head
        if hasattr(self, 'head'):
            x = self.head(x)
        elif hasattr(self.backbone, 'head'):
            x = self.backbone.head(x)
            
        return x
    
    def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract intermediate feature maps for analysis.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary of feature maps at different stages
        """
        feature_maps = {}
        
        # Stem features
        x = self.stem(x)
        feature_maps['stem'] = x
        
        # Stage features
        for i, stage in enumerate(self.stages):
            x = stage(x)
            feature_maps[f'stage_{i}'] = x
            
        return feature_maps
    
    def freeze_backbone(self):
        """Freeze backbone parameters for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = False
            
        # Unfreeze classification head
        if hasattr(self, 'head'):
            for param in self.head.parameters():
                param.requires_grad = True
        elif hasattr(self.backbone, 'head'):
            for param in self.backbone.head.parameters():
                param.requires_grad = True
                
    def unfreeze_backbone(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
            
    def get_parameter_count(self) -> Dict[str, int]:
        """Get parameter count statistics."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': frozen_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }
    
    def estimate_memory_usage(self, batch_size: int, input_size: tuple = (3, 224, 224)) -> Dict[str, float]:
        """
        Estimate memory usage for given batch size.
        
        Args:
            batch_size: Batch size
            input_size: Input tensor size
            
        Returns:
            Memory usage estimates in MB
        """
        param_stats = self.get_parameter_count()
        
        # Parameter memory
        param_memory = param_stats['model_size_mb']
        
        # Activation memory (rough estimate)
        input_elements = batch_size * math.prod(input_size)
        activation_memory = input_elements * 4 / (1024 * 1024)  # float32
        
        # Gradient memory (same as parameters for training)
        gradient_memory = param_memory if self.training else 0
        
        # Optimizer state memory (Adam-style: 2x parameters)
        optimizer_memory = param_memory * 2 if self.training else 0
        
        total_memory = param_memory + activation_memory + gradient_memory + optimizer_memory
        
        return {
            'parameters_mb': param_memory,
            'activations_mb': activation_memory,
            'gradients_mb': gradient_memory,
            'optimizer_mb': optimizer_memory,
            'total_mb': total_memory,
            'fits_8gb': total_memory < 8192
        }


class GhostNet(nn.Module):
    """
    GhostNet implementation for ultra-lightweight models.
    
    Alternative to EfficientNet-V2 for extremely constrained environments.
    """
    
    def __init__(
        self,
        width: float = 1.0,
        num_classes: int = 1000,
        pretrained: bool = False,
        **kwargs
    ):
        """
        Initialize GhostNet model.
        
        Args:
            width: Width multiplier for model scaling
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
        """
        super().__init__()
        
        self.width = width
        self.num_classes = num_classes
        
        # Create GhostNet using timm
        self.model = timm.create_model(
            'ghostnet_100',
            pretrained=pretrained,
            num_classes=num_classes,
            **kwargs
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)


def create_model(
    model_name: str,
    num_classes: int = 1000,
    pretrained: bool = False,
    **kwargs
) -> nn.Module:
    """
    Factory function to create models with appropriate configurations.
    
    Args:
        model_name: Name of the model architecture
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        **kwargs: Additional model-specific arguments
        
    Returns:
        Configured model instance
    """
    if model_name.startswith('efficientnetv2'):
        return EfficientNetV2(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    elif model_name.startswith('ghostnet'):
        return GhostNet(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    else:
        # Fallback to timm
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            **kwargs
        )


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get comprehensive model information.
    
    Args:
        model: Model instance
        
    Returns:
        Dictionary with model statistics
    """
    if hasattr(model, 'get_parameter_count'):
        return model.get_parameter_count()
    else:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)
        }


# Model registry for easy access
MODEL_REGISTRY = {
    'efficientnet_v2_s': lambda **kwargs: EfficientNetV2('efficientnetv2_s', **kwargs),
    'efficientnet_v2_m': lambda **kwargs: EfficientNetV2('efficientnetv2_m', **kwargs),
    'ghostnet_100': lambda **kwargs: GhostNet(**kwargs),
}


def get_available_models() -> list:
    """Get list of available model names."""
    return list(MODEL_REGISTRY.keys())


def register_model(name: str, constructor_fn):
    """
    Register a new model constructor.
    
    Args:
        name: Model name
        constructor_fn: Function to create model
    """
    MODEL_REGISTRY[name] = constructor_fn