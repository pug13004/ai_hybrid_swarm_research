"""
Training utilities and engines for the hybrid augmentation framework.

Provides training loops, engines, and utilities for advanced training
techniques including mixed precision, gradient checkpointing, and
ensemble methods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List, Callable, Tuple, Union
import numpy as np
from dataclasses import dataclass
import time
import logging
from tqdm import tqdm
import math

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logging.warning("MLflow not available")


@dataclass
class TrainingConfig:
    """Configuration for training."""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    use_mixed_precision: bool = True
    use_gradient_checkpointing: bool = True
    gradient_clip_norm: Optional[float] = 1.0
    accumulation_steps: int = 1
    print_freq: int = 10
    eval_freq: int = 1
    save_freq: int = 10
    device: str = 'cuda'


class CosineAnnealingWarmupScheduler:
    """
    Cosine annealing scheduler with linear warmup.
    
    Combines linear warmup with cosine annealing for stable training
    and good final performance.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        min_lr: float = 0.0,
        warmup_start_lr: float = 0.0
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer to schedule
            warmup_epochs: Number of warmup epochs
            max_epochs: Total number of epochs
            min_lr: Minimum learning rate
            warmup_start_lr: Starting learning rate for warmup
        """
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_epoch = 0
        
    def step(self):
        """Update learning rate."""
        self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * \
                 (self.current_epoch / self.warmup_epochs)
        else:
            # Cosine annealing
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.max_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * \
                 (0.5 * (1 + math.cos(math.pi * progress)))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_last_lr(self):
        """Get current learning rate."""
        return [param_group['lr'] for param_group in self.optimizer.param_groups]


class TrainingEngine:
    """
    Main training engine with advanced techniques.
    
    Supports mixed precision, gradient checkpointing, advanced optimizers,
    and comprehensive logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        config: TrainingConfig,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scaler: Optional[GradScaler] = None,
        device: Optional[str] = None,
        use_mlflow: bool = False,
        experiment_name: Optional[str] = None
    ):
        """
        Initialize training engine.
        
        Args:
            model: Model to train
            optimizer: Optimizer
            loss_fn: Loss function
            config: Training configuration
            scheduler: Learning rate scheduler
            scaler: GradScaler for mixed precision
            device: Device to use
            use_mlflow: Whether to use MLflow logging
            experiment_name: MLflow experiment name
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config
        self.scheduler = scheduler
        self.scaler = scaler if config.use_mixed_precision else None
        self.device = device or config.device
        self.use_mlflow = use_mlflow and MLFLOW_AVAILABLE
        
        self.model.to(self.device)
        
        # Setup MLflow
        if self.use_mlflow and experiment_name:
            mlflow.set_experiment(experiment_name)
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.train_losses = []
        self.val_losses = []
        self.metrics = []
        
        self.logger = logging.getLogger(__name__)
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (data, targets) in enumerate(progress_bar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = self.model(data)
                    loss = self.loss_fn(outputs, targets)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config.accumulation_steps == 0:
                    if self.config.gradient_clip_norm:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip_norm
                        )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(data)
                loss = self.loss_fn(outputs, targets)
                loss.backward()
                
                if (batch_idx + 1) % self.config.accumulation_steps == 0:
                    if self.config.gradient_clip_norm:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip_norm
                        )
                    
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / num_batches:.4f}"
            })
            
            if batch_idx % self.config.print_freq == 0:
                self.logger.info(
                    f"Epoch {self.current_epoch + 1}, Batch {batch_idx}/{len(train_loader)}, "
                    f"Loss: {loss.item():.4f}"
                )
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return {'train_loss': avg_loss}
    
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                if self.scaler:
                    with autocast():
                        outputs = self.model(data)
                        loss = self.loss_fn(outputs, targets)
                else:
                    outputs = self.model(data)
                    loss = self.loss_fn(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        avg_loss = total_loss / num_batches
        accuracy = 100.0 * correct / total
        
        self.val_losses.append(avg_loss)
        
        return {'val_loss': avg_loss, 'accuracy': accuracy}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """
        Run complete training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            save_path: Path to save best model
            
        Returns:
            Dictionary with training history
        """
        if self.use_mlflow:
            mlflow.start_run()
            mlflow.log_params(self.config.__dict__)
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch(train_loader)
            
            # Evaluate
            val_metrics = {}
            if val_loader is not None and epoch % self.config.eval_freq == 0:
                val_metrics = self.evaluate(val_loader)
            
            # Update learning rate
            if self.scheduler:
                if hasattr(self.scheduler, 'step'):
                    self.scheduler.step()
                else:
                    self.scheduler.step()
            
            # Log metrics
            log_dict = {**train_metrics, **val_metrics}
            log_dict['learning_rate'] = self.optimizer.param_groups[0]['lr']
            
            if self.use_mlflow:
                mlflow.log_metrics(log_dict, step=epoch)
            
            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.epochs}, "
                f"Train Loss: {train_metrics['train_loss']:.4f}"
            )
            if val_metrics:
                self.logger.info(
                    f"Val Loss: {val_metrics['val_loss']:.4f}, "
                    f"Accuracy: {val_metrics['accuracy']:.2f}%"
                )
            
            # Save best model
            if val_metrics and val_metrics.get('accuracy', 0) > self.best_metric:
                self.best_metric = val_metrics['accuracy']
                if save_path:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'best_metric': self.best_metric,
                        'config': self.config
                    }, save_path)
                    self.logger.info(f"Saved best model with accuracy: {self.best_metric:.2f}%")
            
            # Save checkpoint
            if save_path and epoch % self.config.save_freq == 0:
                checkpoint_path = save_path.replace('.pth', f'_epoch_{epoch}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_losses': self.train_losses,
                    'val_losses': self.val_losses,
                    'config': self.config
                }, checkpoint_path)
        
        total_time = time.time() - start_time
        
        if self.use_mlflow:
            mlflow.log_metric('total_training_time', total_time)
            mlflow.end_run()
        
        self.logger.info(f"Training completed in {total_time:.2f} seconds")
        self.logger.info(f"Best validation accuracy: {self.best_metric:.2f}%")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_metric': self.best_metric
        }
    
    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        self.logger.info(f"Resumed training from epoch {self.current_epoch}")


class SAMTrainingEngine(TrainingEngine):
    """
    Training engine optimized for Sharpness-Aware Minimization.
    """
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train epoch with SAM optimizer."""
        if not hasattr(self.optimizer, 'first_step'):
            # Fallback to regular training if not SAM
            return super().train_epoch(train_loader)
        
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (data, targets) in enumerate(progress_bar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # SAM requires a closure
            def closure():
                self.optimizer.zero_grad()
                
                if self.scaler:
                    with autocast():
                        outputs = self.model(data)
                        loss = self.loss_fn(outputs, targets)
                else:
                    outputs = self.model(data)
                    loss = self.loss_fn(outputs, targets)
                
                return loss
            
            # First SAM step (adversarial perturbation)
            loss = self.optimizer.step(closure)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / num_batches:.4f}"
            })
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return {'train_loss': avg_loss}


def create_training_engine(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    config: TrainingConfig,
    scheduler_type: str = 'cosine_warmup',
    use_mlflow: bool = False,
    experiment_name: Optional[str] = None
) -> TrainingEngine:
    """
    Factory function to create training engines.
    
    Args:
        model: Model to train
        optimizer: Optimizer
        loss_fn: Loss function
        config: Training configuration
        scheduler_type: Type of learning rate scheduler
        use_mlflow: Whether to use MLflow logging
        experiment_name: MLflow experiment name
        
    Returns:
        Configured training engine
    """
    # Create scheduler
    scheduler = None
    if scheduler_type == 'cosine_warmup':
        scheduler = CosineAnnealingWarmupScheduler(
            optimizer,
            warmup_epochs=config.warmup_epochs,
            max_epochs=config.epochs
        )
    elif scheduler_type == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.epochs // 3,
            gamma=0.1
        )
    elif scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs
        )
    
    # Create gradient scaler for mixed precision
    scaler = GradScaler() if config.use_mixed_precision else None
    
    # Determine engine type based on optimizer
    if hasattr(optimizer, 'first_step'):
        engine = SAMTrainingEngine(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            config=config,
            scheduler=scheduler,
            scaler=scaler,
            use_mlflow=use_mlflow,
            experiment_name=experiment_name
        )
    else:
        engine = TrainingEngine(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            config=config,
            scheduler=scheduler,
            scaler=scaler,
            use_mlflow=use_mlflow,
            experiment_name=experiment_name
        )
    
    return engine