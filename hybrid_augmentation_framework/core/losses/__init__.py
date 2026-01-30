"""
Advanced loss functions for the hybrid augmentation framework.

Implements Focal Loss, Label Smoothing, and other loss functions
that improve model calibration, handle class imbalance, and reduce overconfidence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Tuple
import math


class FocalLoss(nn.Module):
    """
    Focal Loss implementation for addressing class imbalance.
    
    Based on "Focal Loss for Dense Object Detection" (Lin et al., 2017).
    Reduces the loss assigned to well-classified examples and focuses
    training on hard examples.
    """
    
    def __init__(
        self,
        alpha: Optional[float] = 1.0,
        gamma: float = 2.0,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for rare class (alpha in [0, 1])
            gamma: Focusing parameter (gamma >= 0)
            reduction: Reduction method ('mean', 'sum', 'none')
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        if reduction not in ['mean', 'sum', 'none']:
            raise ValueError(f"Invalid reduction: {reduction}")
        if gamma < 0:
            raise ValueError(f"Gamma must be non-negative: {gamma}")
        if not 0 <= label_smoothing < 1:
            raise ValueError(f"Label smoothing must be in [0, 1): {label_smoothing}")
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predictions (logits or probabilities)
            targets: Target labels (class indices or one-hot)
            
        Returns:
            Focal loss value
        """
        # Convert logits to probabilities if needed
        if inputs.dim() == targets.dim():
            # Assume inputs are already probabilities
            probs = inputs
        else:
            # Convert logits to probabilities
            probs = F.softmax(inputs, dim=-1)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            num_classes = probs.size(-1)
            if targets.dim() == 1:
                # Convert to one-hot with smoothing
                smooth_targets = torch.full_like(probs, self.label_smoothing / num_classes)
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1 - self.label_smoothing)
                targets = smooth_targets
        
        # Compute focal loss
        if targets.dim() == 1:
            # Class indices format
            nll_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-nll_loss)
            focal_loss = (1 - pt) ** self.gamma * nll_loss
            
            if self.alpha != 1.0:
                # Apply class weighting
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets.float())
                focal_loss = alpha_t * focal_loss
        else:
            # One-hot format
            log_probs = F.log_softmax(inputs, dim=-1)
            nll_loss = -(targets * log_probs).sum(dim=-1)
            pt = (targets * probs).sum(dim=-1)
            focal_loss = (1 - pt) ** self.gamma * nll_loss
            
            if self.alpha != 1.0:
                alpha_t = self.alpha * targets.sum(dim=-1) + (1 - self.alpha) * (1 - targets.sum(dim=-1))
                focal_loss = alpha_t * focal_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross-Entropy Loss.
    
    Based on "Rethinking the Inception Architecture for Computer Vision"
    (Szegedy et al., 2016). Prevents model overconfidence by replacing
    hard one-hot labels with smoothed labels.
    """
    
    def __init__(
        self,
        smoothing: float = 0.1,
        reduction: str = 'mean',
        dim: int = -1
    ):
        """
        Initialize Label Smoothing Loss.
        
        Args:
            smoothing: Smoothing factor (0 <= smoothing < 1)
            reduction: Reduction method ('mean', 'sum', 'none')
            dim: Dimension over which to apply softmax
        """
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction
        self.dim = dim
        
        if not 0 <= smoothing < 1:
            raise ValueError(f"Smoothing must be in [0, 1): {smoothing}")
        if reduction not in ['mean', 'sum', 'none']:
            raise ValueError(f"Invalid reduction: {reduction}")
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing loss.
        
        Args:
            inputs: Model predictions (logits)
            targets: Target labels (class indices)
            
        Returns:
            Label smoothing loss value
        """
        num_classes = inputs.size(self.dim)
        
        # Create smoothed targets
        log_probs = F.log_softmax(inputs, dim=self.dim)
        
        # One-hot encode targets
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.data.unsqueeze(1), 1.0 - self.smoothing)
        
        # Compute cross-entropy with smoothed targets
        loss = -true_dist * log_probs
        loss = loss.sum(dim=self.dim)
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinatorialLoss(nn.Module):
    """
    Combined loss function that combines multiple loss functions.
    
    Supports various combinations like Focal + Label Smoothing,
    Cross-Entropy + Focal, etc.
    """
    
    def __init__(
        self,
        losses: list,
        weights: Optional[list] = None,
        reduction: str = 'mean'
    ):
        """
        Initialize combined loss.
        
        Args:
            losses: List of loss functions
            weights: List of weights for each loss (default: equal weights)
            reduction: Final reduction method
        """
        super().__init__()
        self.losses = nn.ModuleList(losses)
        
        if weights is None:
            self.weights = [1.0] * len(losses)
        else:
            if len(weights) != len(losses):
                raise ValueError(f"Number of weights ({len(weights)}) must match number of losses ({len(losses)})")
            self.weights = weights
        
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            inputs: Model predictions
            targets: Target labels
            
        Returns:
            Combined loss value
        """
        total_loss = 0.0
        
        for loss_fn, weight in zip(self.losses, self.weights):
            loss_val = loss_fn(inputs, targets)
            total_loss += weight * loss_val
        
        # Apply reduction
        if self.reduction == 'mean':
            return total_loss / len(self.losses)
        elif self.reduction == 'sum':
            return total_loss
        else:
            return total_loss


class ExpectationCalibrationLoss(nn.Module):
    """
    Expected Calibration Error (ECE) loss.
    
    Encourages better calibration between confidence and accuracy.
    """
    
    def __init__(
        self,
        num_bins: int = 15,
        reduction: str = 'mean'
    ):
        """
        Initialize ECE loss.
        
        Args:
            num_bins: Number of confidence bins
            reduction: Reduction method
        """
        super().__init__()
        self.num_bins = num_bins
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute ECE loss.
        
        Args:
            inputs: Model predictions (logits)
            targets: Target labels
            
        Returns:
            ECE loss value
        """
        probs = F.softmax(inputs, dim=1)
        confidence, predictions = torch.max(probs, dim=1)
        accuracy = predictions.eq(targets)
        
        # Create bins
        bin_boundaries = torch.linspace(0, 1, self.num_bins + 1, device=inputs.device)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = torch.zeros(1, device=inputs.device)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in current bin
            in_bin = confidence.gt(bin_lower.item()) * confidence.le(bin_upper.item())
            
            if in_bin.sum() > 0:
                bin_accuracy = accuracy[in_bin].float().mean()
                bin_confidence = confidence[in_bin].mean()
                bin_weight = in_bin.float().sum() / in_bin.size(0)
                
                ece += bin_weight * torch.abs(bin_accuracy - bin_confidence)
        
        return ece


class AdaptiveLoss(nn.Module):
    """
    Adaptive loss that adjusts weights during training.
    
    Dynamically balances between multiple loss components based on
    training progress and performance metrics.
    """
    
    def __init__(
        self,
        primary_loss: nn.Module,
        auxiliary_losses: list,
        adaptation_rate: float = 0.01,
        warmup_epochs: int = 10
    ):
        """
        Initialize adaptive loss.
        
        Args:
            primary_loss: Primary loss function
            auxiliary_losses: List of auxiliary loss functions
            adaptation_rate: Rate of weight adaptation
            warmup_epochs: Number of epochs before adaptation starts
        """
        super().__init__()
        self.primary_loss = primary_loss
        self.auxiliary_losses = nn.ModuleList(auxiliary_losses)
        self.adaptation_rate = adaptation_rate
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
        # Initialize auxiliary weights
        self.aux_weights = nn.Parameter(torch.ones(len(auxiliary_losses)))
    
    def update_epoch(self, epoch: int):
        """Update current epoch for warmup."""
        self.current_epoch = epoch
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute adaptive loss.
        
        Args:
            inputs: Model predictions
            targets: Target labels
            
        Returns:
            Adaptive loss value
        """
        # Primary loss
        primary_val = self.primary_loss(inputs, targets)
        
        if self.current_epoch < self.warmup_epochs:
            # Only use primary loss during warmup
            return primary_val
        
        # Compute auxiliary losses
        aux_vals = []
        for aux_loss in self.auxiliary_losses:
            aux_val = aux_loss(inputs, targets)
            aux_vals.append(aux_val)
        
        # Adaptive weighting
        aux_weights_normalized = F.softmax(self.aux_weights, dim=0)
        aux_loss = sum(w * val for w, val in zip(aux_weights_normalized, aux_vals))
        
        return primary_val + aux_loss


def create_loss(
    name: str,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss functions.
    
    Args:
        name: Loss function name
        **kwargs: Loss-specific arguments
        
    Returns:
        Configured loss function
    """
    if name.lower() == 'crossentropy':
        return nn.CrossEntropyLoss(**kwargs)
    elif name.lower() == 'focal':
        return FocalLoss(**kwargs)
    elif name.lower() == 'label_smoothing':
        return LabelSmoothingLoss(**kwargs)
    elif name.lower() == 'combined':
        losses = kwargs.pop('losses', [])
        return CombinatorialLoss(losses, **kwargs)
    elif name.lower() == 'ece':
        return ExpectationCalibrationLoss(**kwargs)
    elif name.lower() == 'adaptive':
        return AdaptiveLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss function: {name}")


# Loss function registry
LOSS_REGISTRY = {
    'crossentropy': nn.CrossEntropyLoss,
    'focal': FocalLoss,
    'label_smoothing': LabelSmoothingLoss,
    'combined': CombinatorialLoss,
    'ece': ExpectationCalibrationLoss,
    'adaptive': AdaptiveLoss,
}


def get_available_losses() -> list:
    """Get list of available loss function names."""
    return list(LOSS_REGISTRY.keys())


def register_loss(name: str, loss_class):
    """
    Register a new loss function.
    
    Args:
        name: Loss function name
        loss_class: Loss function class
    """
    LOSS_REGISTRY[name] = loss_class


def create_focal_label_smoothing_loss(
    alpha: float = 1.0,
    gamma: float = 2.0,
    smoothing: float = 0.1,
    **kwargs
) -> nn.Module:
    """
    Create a combined Focal + Label Smoothing loss.
    
    Args:
        alpha: Focal loss alpha parameter
        gamma: Focal loss gamma parameter
        smoothing: Label smoothing factor
        **kwargs: Additional arguments
        
    Returns:
        Combined loss function
    """
    focal_loss = FocalLoss(alpha=alpha, gamma=gamma, label_smoothing=smoothing, **kwargs)
    return focal_loss