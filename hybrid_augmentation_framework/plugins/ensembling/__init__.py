"""
Ensembling techniques for improved generalization.

Implements Stochastic Weight Averaging (SWA), Snapshot Ensembling,
and other ensemble methods for better model performance.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Union
import copy
import numpy as np
import os
from pathlib import Path


class SWAEngine:
    """
    Stochastic Weight Averaging Engine.
    
    Implements SWA from "Averaging Weights Leads to Wider Optima and 
    Better Generalization" (Izmailov et al., 2018).
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        swa_start: int = 10,
        swa_lr: float = 1e-3,
        update_freq: int = 5,
        device: Optional[str] = None
    ):
        """
        Initialize SWA engine.
        
        Args:
            model: Model to average
            optimizer: Model optimizer
            swa_start: Epoch to start SWA
            swa_lr: Learning rate for SWA updates
            update_freq: Frequency of SWA updates
            device: Device to store SWA model
        """
        self.model = model
        self.optimizer = optimizer
        self.swa_start = swa_start
        self.swa_lr = swa_lr
        self.update_freq = update_freq
        self.device = device or next(model.parameters()).device
        
        # Create SWA model copy
        self.swa_model = copy.deepcopy(model).to(self.device)
        
        # SWA state
        self.n_updates = 0
        self.swa_scheduler = None
        self.original_lrs = None
        
        # Store original learning rates
        self.original_lrs = [group['lr'] for group in optimizer.param_groups]
    
    def update_swa(self, epoch: int):
        """
        Update SWA model if conditions are met.
        
        Args:
            epoch: Current epoch
        """
        if epoch >= self.swa_start and (epoch - self.swa_start) % self.update_freq == 0:
            self._update_swa_weights()
    
    def _update_swa_weights(self):
        """Update SWA model weights."""
        self.n_updates += 1
        
        for swa_param, param in zip(self.swa_model.parameters(), self.model.parameters()):
            swa_param.data.add_(param.data - swa_param.data, alpha=1.0 / self.n_updates)
        
        print(f"SWA updated ({self.n_updates} updates)")
    
    def switch_to_swa(self, train_loader):
        """
        Switch optimizer to SWA learning rate.
        
        Args:
            train_loader: Training data loader for batch count
        """
        # Create SWA scheduler
        self.swa_scheduler = torch.optim.lr_scheduler.ConstantLR(
            self.optimizer,
            factor=1.0,
            total_iters=len(train_loader) * (self.swa_lr / self.original_lrs[0])
        )
        
        # Update learning rates
        for i, group in enumerate(self.optimizer.param_groups):
            group['lr'] = self.swa_lr
    
    def get_swa_model(self) -> nn.Module:
        """Get the SWA-averaged model."""
        return self.swa_model
    
    def save_swa_model(self, path: str):
        """Save SWA model to disk."""
        torch.save({
            'swa_model_state_dict': self.swa_model.state_dict(),
            'n_updates': self.n_updates,
            'swa_start': self.swa_start,
            'swa_lr': self.swa_lr
        }, path)
    
    def load_swa_model(self, path: str):
        """Load SWA model from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.swa_model.load_state_dict(checkpoint['swa_model_state_dict'])
        self.n_updates = checkpoint['n_updates']


class SnapshotEngine:
    """
    Snapshot Ensembling Engine.
    
    Implements snapshot ensembling from "Snapshot Ensembles: Train 1, 
    get M for free" (Huang et al., 2017).
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        cycle_length: int = 10,
        max_snapshots: int = 5,
        lr_min: float = 1e-4,
        lr_max: float = 1e-2,
        save_dir: Optional[str] = None
    ):
        """
        Initialize snapshot engine.
        
        Args:
            model: Model to create snapshots of
            optimizer: Model optimizer
            cycle_length: Length of each cosine cycle
            max_snapshots: Maximum number of snapshots
            lr_min: Minimum learning rate
            lr_max: Maximum learning rate
            save_dir: Directory to save snapshots
        """
        self.model = model
        self.optimizer = optimizer
        self.cycle_length = cycle_length
        self.max_snapshots = max_snapshots
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.save_dir = save_dir
        
        # Snapshot state
        self.snapshots = []
        self.current_cycle = 0
        self.scheduler = None
        
        # Create save directory
        if self.save_dir:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        
        # Create cosine scheduler
        self._create_scheduler()
    
    def _create_scheduler(self):
        """Create cosine annealing scheduler."""
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.cycle_length,
            eta_min=self.lr_min
        )
        
        # Update learning rate to max
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr_max
    
    def step(self, epoch: int):
        """
        Step the scheduler and take snapshot if needed.
        
        Args:
            epoch: Current epoch
        """
        if self.scheduler:
            self.scheduler.step()
        
        # Check if we're at the end of a cycle
        if epoch > 0 and (epoch - 1) % self.cycle_length == 0:
            self._take_snapshot(epoch - 1)
            self.current_cycle += 1
            
            # Reset scheduler for next cycle
            if len(self.snapshots) < self.max_snapshots:
                self._create_scheduler()
    
    def _take_snapshot(self, epoch: int):
        """Take a snapshot of the current model."""
        if len(self.snapshots) >= self.max_snapshots:
            return
        
        # Copy model state
        snapshot = copy.deepcopy(self.model.state_dict())
        self.snapshots.append({
            'epoch': epoch,
            'state_dict': snapshot,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        })
        
        # Save to disk if directory specified
        if self.save_dir:
            snapshot_path = Path(self.save_dir) / f'snapshot_{epoch}.pth'
            torch.save(snapshot, snapshot_path)
        
        print(f"Snapshot taken at epoch {epoch} (lr: {self.optimizer.param_groups[0]['lr']:.6f})")
    
    def get_snapshots(self) -> List[Dict]:
        """Get all snapshots."""
        return self.snapshots
    
    def load_snapshot(self, model: nn.Module, snapshot_idx: int):
        """
        Load a specific snapshot into a model.
        
        Args:
            model: Model to load snapshot into
            snapshot_idx: Index of snapshot to load
        """
        if 0 <= snapshot_idx < len(self.snapshots):
            model.load_state_dict(self.snapshots[snapshot_idx]['state_dict'])
            return True
        return False
    
    def ensemble_predict(self, model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        """
        Make ensemble predictions using all snapshots.
        
        Args:
            model: Base model
            inputs: Input tensor
            
        Returns:
            Ensemble predictions
        """
        if not self.snapshots:
            return model(inputs)
        
        predictions = []
        
        # Predict with current model
        model.eval()
        with torch.no_grad():
            predictions.append(model(inputs))
        
        # Predict with snapshots
        original_state = copy.deepcopy(model.state_dict())
        
        for snapshot in self.snapshots:
            model.load_state_dict(snapshot['state_dict'])
            model.eval()
            with torch.no_grad():
                predictions.append(model(inputs))
        
        # Restore original model
        model.load_state_dict(original_state)
        
        # Average predictions
        return torch.mean(torch.stack(predictions), dim=0)


class EnsembleEngine:
    """
    General ensemble engine for combining multiple models.
    
    Supports various ensemble strategies including voting, averaging,
    and weighted ensembling.
    """
    
    def __init__(
        self,
        models: List[nn.Module],
        ensemble_method: str = 'averaging',
        weights: Optional[List[float]] = None
    ):
        """
        Initialize ensemble engine.
        
        Args:
            models: List of models to ensemble
            ensemble_method: Method for combining predictions
            weights: Weights for weighted averaging (if applicable)
        """
        self.models = models
        self.ensemble_method = ensemble_method
        self.weights = weights
        
        if self.weights is None:
            self.weights = [1.0] * len(models)
        
        if len(self.weights) != len(models):
            raise ValueError("Number of weights must match number of models")
        
        # Normalize weights
        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]
    
    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Make ensemble predictions.
        
        Args:
            inputs: Input tensor
            
        Returns:
            Ensemble predictions
        """
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(inputs)
                predictions.append(pred)
        
        # Combine predictions
        if self.ensemble_method == 'averaging':
            return torch.mean(torch.stack(predictions), dim=0)
        elif self.ensemble_method == 'weighted':
            weighted_preds = [w * p for w, p in zip(self.weights, predictions)]
            return torch.sum(torch.stack(weighted_preds), dim=0)
        elif self.ensemble_method == 'max_voting':
            # For classification
            stacked_preds = torch.stack(predictions)
            return torch.max(stacked_preds, dim=0)[0]
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
    
    def evaluate(self, test_loader) -> Dict[str, float]:
        """
        Evaluate ensemble on test set.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Evaluation metrics
        """
        self.models[0].eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                outputs = self.predict(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        accuracy = 100.0 * correct / total
        return {'accuracy': accuracy}


def create_ensemble_engine(
    models: List[nn.Module],
    method: str = 'averaging',
    weights: Optional[List[float]] = None
) -> EnsembleEngine:
    """
    Factory function to create ensemble engines.
    
    Args:
        models: List of models to ensemble
        method: Ensemble method
        weights: Optional weights for weighted ensemble
        
    Returns:
        Configured ensemble engine
    """
    return EnsembleEngine(models, method, weights)