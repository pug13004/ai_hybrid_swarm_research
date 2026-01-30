"""
MixDiff Integration with Barlow Twins SSL Framework
Advanced representation learning for low-data competition regimes (RQ3)
Combines diffusion models with self-supervised learning using Barlow Twins
Creates "hard positive pairs" for redundancy-reduction objective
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
class SSLState:
    """State tracking for self-supervised learning"""
    representation_dim: int
    loss_value: float
    invariance_loss: float
    reduction_loss: float
    augmentation_strength: float
    representation_quality: float
    downstream_performance: float


class DiffusionAugmentation:
    """
    Diffusion-based data augmentation for SSL
    Generates synthetic positive pairs using diffusion models
    """
    
    def __init__(self, diffusion_model: nn.Module = None, 
                 timesteps: int = 1000, beta_start: float = 1e-4, 
                 beta_end: float = 2e-2, img_size: int = 32):
        self.diffusion_model = diffusion_model
        self.timesteps = timesteps
        self.img_size = img_size
        
        # Create beta schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(
            self.alphas_cumprod[:-1], (1, 0), value=1.0
        )
        
        # Pre-compute values for sampling
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # Posterior variance
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
    def diffuse_forward(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process: q(x_t | x_0)
        """
        device = x0.device
        noise = torch.randn_like(x0)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x0.shape
        )
        
        # Mean + variance
        noisy_image = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        return noisy_image, noise
    
    def sample_timestep(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Sample timestep: p(x_{t-1} | x_t)
        """
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x.shape)
        
        # Mean
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )
        
        if torch.all(t == 0):
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    def generate_augmented_sample(self, x: torch.Tensor, diffusion_steps: int = 50) -> torch.Tensor:
        """
        Generate diffusion-augmented sample from original image
        """
        if self.diffusion_model is None:
            # Fallback to simple noise-based augmentation
            return self._simple_diffusion_augmentation(x)
        
        device = x.device
        
        # Start with noise
        img = torch.randn_like(x)
        
        # Denoise for specified number of steps
        timesteps = torch.linspace(self.timesteps - 1, 0, diffusion_steps).long()
        
        for i in range(diffusion_steps):
            t = torch.full((x.size(0),), timesteps[i], device=device, dtype=torch.long)
            img = self.sample_timestep(self.diffusion_model, img, t)
        
        return img
    
    def _simple_diffusion_augmentation(self, x: torch.Tensor) -> torch.Tensor:
        """Simple diffusion-like augmentation when no model is available"""
        # Add structured noise
        noise_level = torch.rand(1) * 0.3  # Variable noise level
        noise = torch.randn_like(x) * noise_level
        
        # Apply slight Gaussian blur simulation
        kernel_size = 3
        blur_kernel = torch.ones(1, 1, kernel_size, kernel_size, device=x.device) / (kernel_size ** 2)
        
        # Apply blur to each channel
        blurred = F.conv2d(
            x.view(-1, 1, x.size(-2), x.size(-1)), 
            blur_kernel, 
            padding=kernel_size//2
        ).view_as(x)
        
        # Mix original and blurred with noise
        alpha = torch.rand(1) * 0.5
        augmented = alpha * x + (1 - alpha) * blurred + noise
        
        return torch.clamp(augmented, 0, 1)
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """Extract values from tensor at specified timesteps"""
        batch_size = t.shape[0]
        out = a.to(t.device).gather(0, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


class BarlowTwinsLoss:
    """
    Barlow Twins loss function for self-supervised learning
    Encourages invariance while reducing redundancy between embeddings
    """
    
    def __init__(self, lambd: float = 5e-3, scale_factor: float = 1.0):
        self.lambd = lambd
        self.scale_factor = scale_factor
        
    def __call__(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Barlow Twins loss
        
        Args:
            z1, z2: Embeddings from two augmented views
            
        Returns:
            total_loss, invariance_loss, reduction_loss
        """
        # Normalize embeddings
        z1_norm = (z1 - z1.mean(dim=0)) / z1.std(dim=0)
        z2_norm = (z2 - z2.mean(dim=0)) / z2.std(dim=0)
        
        # Cross-correlation matrix
        batch_size = z1.size(0)
        c = torch.matmul(z1_norm.T, z2_norm) / batch_size
        
        # Loss function
        c_diff = (c - torch.eye(c.size(0), device=c.device)).pow(2)
        
        # Separate invariance and reduction losses
        invariance_loss = torch.diagonal(c_diff).sum()  # Diagonal elements
        reduction_loss = c_diff.sum() - invariance_loss  # Off-diagonal elements
        
        # Total loss
        total_loss = invariance_loss + self.lambd * reduction_loss
        
        return total_loss * self.scale_factor, invariance_loss, reduction_loss


class MixDiffSSL:
    """
    MixDiff: Combines diffusion augmentation with Barlow Twins SSL
    Creates hard positive pairs through diffusion-based augmentation
    """
    
    def __init__(self, encoder: nn.Module, projection_head: nn.Module,
                 representation_dim: int = 128, lambda_bt: float = 5e-3,
                 diffusion_steps: int = 50, augmentation_strength: float = 0.5):
        
        self.encoder = encoder
        self.projection_head = projection_head
        self.representation_dim = representation_dim
        self.lambda_bt = lambda_bt
        self.diffusion_steps = diffusion_steps
        self.augmentation_strength = augmentation_strength
        
        # Initialize components
        self.diffusion_aug = DiffusionAugmentation(timesteps=1000)
        self.barlow_loss = BarlowTwinsLoss(lambd=lambda_bt)
        
        # Training state
        self.ssl_state = SSLState(
            representation_dim=representation_dim,
            loss_value=0.0,
            invariance_loss=0.0,
            reduction_loss=0.0,
            augmentation_strength=augmentation_strength,
            representation_quality=0.0,
            downstream_performance=0.0
        )
        
        # History tracking
        self.training_history = []
        self.best_rep_quality = 0.0
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for MixDiff SSL
        
        Args:
            x: Input images
            
        Returns:
            Dict containing embeddings and losses
        """
        # Generate two augmented views
        # View 1: Standard augmentation + MixDiff
        x1 = self._standard_augmentation(x)
        x1_diff = self.diffusion_aug.generate_augmented_sample(x1, self.diffusion_steps)
        
        # View 2: Standard augmentation + different MixDiff
        x2 = self._standard_augmentation(x)
        x2_diff = self.diffusion_aug.generate_augmented_sample(x2, self.diffusion_steps)
        
        # Mix original and augmented samples
        alpha = self.augmentation_strength
        x1_mix = alpha * x1 + (1 - alpha) * x1_diff
        x2_mix = alpha * x2 + (1 - alpha) * x2_diff
        
        # Encode both views
        with torch.no_grad():
            # Get encoder features (no gradient for encoder if frozen)
            feat1 = self.encoder(x1_mix)
            feat2 = self.encoder(x2_mix)
        else:
            feat1 = self.encoder(x1_mix)
            feat2 = self.encoder(x2_mix)
        
        # Project to embedding space
        z1 = self.projection_head(feat1)
        z2 = self.projection_head(feat2)
        
        # Compute Barlow Twins loss
        total_loss, invariance_loss, reduction_loss = self.barlow_loss(z1, z2)
        
        # Update state
        self.ssl_state.loss_value = total_loss.item()
        self.ssl_state.invariance_loss = invariance_loss.item()
        self.ssl_state.reduction_loss = reduction_loss.item()
        
        return {
            'embeddings': (z1, z2),
            'features': (feat1, feat2),
            'total_loss': total_loss,
            'invariance_loss': invariance_loss,
            'reduction_loss': reduction_loss,
            'augmented_views': (x1_mix, x2_mix)
        }
    
    def _standard_augmentation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply standard image augmentations"""
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            x = torch.flip(x, dims=[-1])
        
        # Random crop (simplified)
        if torch.rand(1) > 0.5:
            # Simple implementation: pad then crop
            pad_size = 4
            x_padded = F.pad(x, (pad_size, pad_size, pad_size, pad_size), mode='reflect')
            
            # Random crop back to original size
            crop_x = torch.randint(0, 2 * pad_size, (1,)).item()
            crop_y = torch.randint(0, 2 * pad_size, (1,)).item()
            
            x = x_padded[:, :, crop_y:crop_y+x.size(-2), crop_x:crop_x+x.size(-1)]
        
        # Random brightness/contrast adjustment
        if torch.rand(1) > 0.5:
            brightness_factor = 0.8 + 0.4 * torch.rand(1).item()
            x = x * brightness_factor
        
        # Random color jitter (simplified)
        if torch.rand(1) > 0.5:
            color_factor = 0.8 + 0.4 * torch.rand(x.size(0), 1, 1, 1)
            x = x * color_factor
        
        # Clamp to valid range
        x = torch.clamp(x, 0, 1)
        
        return x
    
    def evaluate_representation_quality(self, dataloader: torch.utils.data.DataLoader,
                                      linear_probe: bool = True) -> float:
        """
        Evaluate representation quality using linear probe or other metrics
        
        Args:
            dataloader: Test data loader
            linear_probe: Whether to train a linear probe for evaluation
            
        Returns:
            Representation quality score
        """
        self.encoder.eval()
        self.projection_head.eval()
        
        # Collect features and labels
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    x, y = batch[0], batch[1]
                else:
                    x, y = batch, torch.arange(batch.size(0))  # Dummy labels
                
                features = self.encoder(x)
                all_features.append(features)
                all_labels.append(y)
        
        features = torch.cat(all_features, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        if linear_probe:
            # Train simple linear classifier
            return self._train_linear_probe(features, labels)
        else:
            # Use intrinsic metrics
            return self._compute_intrinsic_metrics(features)
    
    def _train_linear_probe(self, features: torch.Tensor, labels: torch.Tensor) -> float:
        """Train linear probe and return accuracy"""
        # Normalize features
        features_norm = F.normalize(features, dim=1)
        
        # Split for validation
        split_idx = int(0.8 * features.size(0))
        train_features, val_features = features_norm[:split_idx], features_norm[split_idx:]
        train_labels, val_labels = labels[:split_idx], labels[split_idx:]
        
        # Simple linear classifier using pseudoinverse
        if train_features.size(0) > train_features.size(1):
            # Direct solution
            weights = torch.linalg.pinv(train_features) @ F.one_hot(train_labels).float()
        else:
            # Regularized solution
            lambda_reg = 1e-3
            weights = torch.linalg.solve(
                train_features.T @ train_features + lambda_reg * torch.eye(train_features.size(1)),
                train_features.T @ F.one_hot(train_labels).float()
            )
        
        # Evaluate on validation set
        val_pred = val_features @ weights
        val_pred_labels = val_pred.argmax(dim=1)
        accuracy = (val_pred_labels == val_labels).float().mean().item()
        
        return accuracy
    
    def _compute_intrinsic_metrics(self, features: torch.Tensor) -> float:
        """Compute intrinsic representation quality metrics"""
        # Normalized features
        features_norm = F.normalize(features, dim=1)
        
        # Compute pairwise distances
        distances = 1.0 - torch.mm(features_norm, features_norm.t())
        
        # Compute metrics
        avg_distance = distances.mean().item()
        std_distance = distances.std().item()
        
        # Compute neighborhood preservation (simplified)
        k = 10
        sorted_distances, _ = torch.sort(distances, dim=1)
        local_density = sorted_distances[:, 1:k+1].mean(dim=1).std().item()
        
        # Combined quality score (higher is better)
        quality_score = 1.0 / (1.0 + avg_distance + 0.1 * std_distance + local_density)
        
        return quality_score
    
    def update_augmentation_strength(self, current_loss: float, target_loss: float):
        """Adaptively update augmentation strength based on training progress"""
        if current_loss > target_loss * 1.2:  # Loss too high
            # Reduce augmentation strength
            self.augmentation_strength *= 0.95
        elif current_loss < target_loss * 0.8:  # Loss too low
            # Increase augmentation strength
            self.augmentation_strength *= 1.05
        
        # Clamp to reasonable range
        self.augmentation_strength = max(0.1, min(0.9, self.augmentation_strength))
        self.ssl_state.augmentation_strength = self.augmentation_strength
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        if not self.training_history:
            return {}
        
        recent_losses = [h.loss_value for h in self.training_history[-10:]]
        
        return {
            'total_iterations': len(self.training_history),
            'current_loss': self.ssl_state.loss_value,
            'current_invariance_loss': self.ssl_state.invariance_loss,
            'current_reduction_loss': self.ssl_state.reduction_loss,
            'avg_recent_loss': np.mean(recent_losses),
            'loss_std_recent': np.std(recent_losses),
            'augmentation_strength': self.augmentation_strength,
            'representation_quality': self.ssl_state.representation_quality,
            'best_rep_quality': self.best_rep_quality,
            'lambda_bt': self.lambda_bt,
            'diffusion_steps': self.diffusion_steps
        }


class MixDiffFactory:
    """Factory for creating MixDiff models with different configurations"""
    
    @staticmethod
    def create_resnet_mixdiff(num_classes: int = 10, img_size: int = 32,
                             representation_dim: int = 128) -> MixDiffSSL:
        """Create MixDiff with ResNet encoder"""
        
        class ResNetEncoder(nn.Module):
            def __init__(self, num_classes: int):
                super().__init__()
                # Simplified ResNet-like encoder
                self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
                self.bn1 = nn.BatchNorm2d(64)
                self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
                self.bn2 = nn.BatchNorm2d(128)
                self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
                self.bn3 = nn.BatchNorm2d(256)
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                
            def forward(self, x):
                x = F.relu(self.bn1(self.conv1(x)))
                x = F.max_pool2d(x, 2)
                x = F.relu(self.bn2(self.conv2(x)))
                x = F.max_pool2d(x, 2)
                x = F.relu(self.bn3(self.conv3(x)))
                x = self.pool(x)
                x = x.view(x.size(0), -1)
                return x
        
        class ProjectionHead(nn.Module):
            def __init__(self, input_dim: int, output_dim: int):
                super().__init__()
                self.fc1 = nn.Linear(input_dim, input_dim)
                self.fc2 = nn.Linear(input_dim, output_dim)
                
            def forward(self, x):
                x = F.relu(self.fc1(x))
                x = self.fc2(x)
                return F.normalize(x, dim=1)
        
        encoder = ResNetEncoder(num_classes)
        # Get feature dimension by passing dummy input
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, img_size, img_size)
            feature_dim = encoder(dummy_input).size(1)
        
        projection_head = ProjectionHead(feature_dim, representation_dim)
        
        return MixDiffSSL(
            encoder=encoder,
            projection_head=projection_head,
            representation_dim=representation_dim,
            lambda_bt=5e-3,
            diffusion_steps=50
        )
    
    @staticmethod
    def create_vit_mixdiff(num_classes: int = 10, img_size: int = 32,
                         patch_size: int = 4, representation_dim: int = 128) -> MixDiffSSL:
        """Create MixDiff with Vision Transformer encoder"""
        
        class ViTEncoder(nn.Module):
            def __init__(self, img_size: int = 32, patch_size: int = 4, 
                        num_patches: int = None, embed_dim: int = 256):
                super().__init__()
                self.patch_size = patch_size
                self.num_patches = (img_size // patch_size) ** 2
                self.embed_dim = embed_dim
                
                # Patch embedding
                self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
                
                # Position embedding
                self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))
                
                # Transformer blocks (simplified)
                self.transformer = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=embed_dim,
                        nhead=8,
                        dim_feedforward=embed_dim * 4,
                        batch_first=True
                    ),
                    num_layers=4
                )
                
            def forward(self, x):
                # Patch embedding
                x = self.patch_embed(x)  # (B, C, H, W)
                x = x.flatten(2).transpose(1, 2)  # (B, N, C)
                
                # Add position embedding
                x = x + self.pos_embed
                
                # Transformer
                x = self.transformer(x)
                
                # Global average pooling
                x = x.mean(dim=1)
                
                return x
        
        class ProjectionHead(nn.Module):
            def __init__(self, input_dim: int, output_dim: int):
                super().__init__()
                self.fc1 = nn.Linear(input_dim, input_dim)
                self.fc2 = nn.Linear(input_dim, output_dim)
                
            def forward(self, x):
                x = F.relu(self.fc1(x))
                x = self.fc2(x)
                return F.normalize(x, dim=1)
        
        encoder = ViTEncoder(img_size, patch_size)
        projection_head = ProjectionHead(256, representation_dim)
        
        return MixDiffSSL(
            encoder=encoder,
            projection_head=projection_head,
            representation_dim=representation_dim,
            lambda_bt=5e-3,
            diffusion_steps=50
        )


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create MixDiff model
    mixdiff = MixDiffFactory.create_resnet_mixdiff(num_classes=10)
    mixdiff = mixdiff.to(device)
    
    # Create dummy data
    x = torch.randn(16, 3, 32, 32).to(device)
    
    # Forward pass
    results = mixdiff(x)
    
    print(f"Total loss: {results['total_loss'].item():.4f}")
    print(f"Invariance loss: {results['invariance_loss'].item():.4f}")
    print(f"Reduction loss: {results['reduction_loss'].item():.4f}")
    print(f"Embedding shapes: {[z.shape for z in results['embeddings']]}")
    
    # Get training summary
    summary = mixdiff.get_training_summary()
    print(f"Augmentation strength: {summary.get('augmentation_strength', 0):.3f}")
    print(f"Representation quality: {summary.get('representation_quality', 0):.4f}")