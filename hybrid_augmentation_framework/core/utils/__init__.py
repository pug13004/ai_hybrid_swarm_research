"""
Utilities for the hybrid augmentation framework.

Common utilities, data processing, and helper functions.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union
import random
import os
import logging
from pathlib import Path
import json
import yaml
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class ExperimentConfig:
    """Configuration for experiments."""
    name: str
    model: str
    optimizer: str
    loss: str
    batch_size: int
    learning_rate: float
    epochs: int
    use_mixed_precision: bool = True
    use_gradient_checkpointing: bool = True
    seed: int = 42


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': frozen
    }


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb


def calculate_memory_usage(
    batch_size: int,
    input_shape: Tuple[int, ...],
    model: nn.Module,
    dtype: torch.dtype = torch.float32
) -> Dict[str, float]:
    """
    Calculate estimated memory usage.
    
    Args:
        batch_size: Batch size
        input_shape: Input tensor shape (excluding batch dimension)
        model: Model to analyze
        dtype: Data type
        
    Returns:
        Memory usage estimates in MB
    """
    # Parameter memory
    param_size = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    
    # Input memory
    input_size = batch_size * np.prod(input_shape) * torch.tensor([], dtype=dtype).element_size() / (1024 ** 2)
    
    # Gradient memory (same as parameters during training)
    gradient_size = param_size
    
    # Optimizer state memory (Adam-style: 2x parameters)
    optimizer_size = param_size * 2
    
    # Activation memory (rough estimate: 2x input size for intermediate layers)
    activation_size = input_size * 2
    
    total_size = param_size + input_size + gradient_size + optimizer_size + activation_size
    
    return {
        'parameters_mb': param_size,
        'input_mb': input_size,
        'gradients_mb': gradient_size,
        'optimizer_mb': optimizer_size,
        'activations_mb': activation_size,
        'total_mb': total_size,
        'fits_8gb': total_size < 8192,
        'fits_16gb': total_size < 16384
    }


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from JSON or YAML file."""
    config_path = Path(config_path)
    
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def save_config(config: Dict[str, Any], config_path: Union[str, Path]):
    """Save configuration to JSON or YAML file."""
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False, indent=2)
        elif config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def create_experiment_dir(base_dir: Union[str, Path], experiment_name: str) -> Path:
    """Create experiment directory with unique name."""
    base_dir = Path(base_dir)
    timestamp = int(time.time())
    
    # Generate unique experiment name
    experiment_id = f"{experiment_name}_{timestamp}"
    experiment_dir = base_dir / experiment_id
    
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (experiment_dir / 'checkpoints').mkdir(exist_ok=True)
    (experiment_dir / 'logs').mkdir(exist_ok=True)
    (experiment_dir / 'results').mkdir(exist_ok=True)
    (experiment_dir / 'configs').mkdir(exist_ok=True)
    
    return experiment_dir


def log_experiment_info(
    experiment_dir: Path,
    config: Dict[str, Any],
    model: nn.Module,
    device: str
):
    """Log experiment information to files."""
    # Save configuration
    save_config(config, experiment_dir / 'configs' / 'config.yaml')
    
    # Log model information
    model_info = {
        'model_class': model.__class__.__name__,
        'parameter_count': count_parameters(model),
        'model_size_mb': get_model_size_mb(model),
        'device': device,
        'mixed_precision': config.get('use_mixed_precision', False)
    }
    
    with open(experiment_dir / 'logs' / 'model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    # Log git information if available
    try:
        import git
        repo = git.Repo(search_parent_directories=True)
        git_info = {
            'commit_hash': repo.head.commit.hexsha,
            'branch': repo.active_branch.name,
            'is_dirty': repo.is_dirty(untracked_files=True)
        }
        
        with open(experiment_dir / 'logs' / 'git_info.json', 'w') as f:
            json.dump(git_info, f, indent=2)
    except Exception:
        pass


def validate_gpu_memory(model: nn.Module, batch_size: int, input_shape: Tuple[int, ...]) -> bool:
    """
    Validate if model fits in GPU memory.
    
    Args:
        model: Model to validate
        batch_size: Batch size to test
        input_shape: Input tensor shape
        
    Returns:
        True if model fits in memory
    """
    if not torch.cuda.is_available():
        return False
    
    try:
        model = model.cuda()
        
        # Create dummy input
        dummy_input = torch.randn(batch_size, *input_shape).cuda()
        
        # Forward pass
        with torch.no_grad():
            _ = model(dummy_input)
        
        # Clean up
        del dummy_input
        torch.cuda.empty_cache()
        
        return True
    except RuntimeError:
        # Clean up on error
        torch.cuda.empty_cache()
        return False


def find_optimal_batch_size(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    max_batch_size: int = 64,
    min_batch_size: int = 4
) -> int:
    """
    Find optimal batch size that fits in GPU memory.
    
    Args:
        model: Model to test
        input_shape: Input tensor shape
        max_batch_size: Maximum batch size to try
        min_batch_size: Minimum batch size to return
        
    Returns:
        Optimal batch size
    """
    if not torch.cuda.is_available():
        return min_batch_size
    
    # Binary search for optimal batch size
    low, high = min_batch_size, max_batch_size
    optimal_size = min_batch_size
    
    while low <= high:
        mid = (low + high) // 2
        
        if validate_gpu_memory(model, mid, input_shape):
            optimal_size = mid
            low = mid + 1
        else:
            high = mid - 1
    
    return optimal_size


def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None):
    """Setup logging configuration."""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )


def get_device() -> str:
    """Get appropriate device for computation."""
    if torch.cuda.is_available():
        # Check GPU memory
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if gpu_memory >= 8:
            return 'cuda'
        else:
            logging.warning(f"GPU has only {gpu_memory:.1f}GB memory, may be insufficient")
            return 'cuda'
    else:
        logging.warning("CUDA not available, using CPU")
        return 'cpu'


def calculate_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> float:
    """
    Calculate FLOPs for the model (rough estimate).
    
    Args:
        model: Model to analyze
        input_shape: Input tensor shape
        
    Returns:
        Estimated FLOPs in GigaFLOPs
    """
    try:
        from thop import profile
        dummy_input = torch.randn(1, *input_shape)
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        return flops / 1e9  # Convert to GigaFLOPs
    except ImportError:
        logging.warning("thop not available, cannot calculate FLOPs accurately")
        return 0.0


def create_data_hash(data: Any) -> str:
    """Create hash for data reproducibility."""
    if isinstance(data, (dict, list)):
        data_str = json.dumps(data, sort_keys=True)
    else:
        data_str = str(data)
    
    return hashlib.md5(data_str.encode()).hexdigest()


class Timer:
    """Simple timer for measuring execution time."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Start timing."""
        self.start_time = time.time()
    
    def stop(self):
        """Stop timing."""
        self.end_time = time.time()
    
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division with default value for division by zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def moving_average(data: List[float], window_size: int) -> List[float]:
    """Calculate moving average of data."""
    if window_size >= len(data):
        return [sum(data) / len(data)] * len(data)
    
    result = []
    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        end = i + 1
        result.append(sum(data[start:end]) / (end - start))
    
    return result


def format_time(seconds: float) -> str:
    """Format time in human readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        remaining_seconds = seconds % 60
        return f"{int(minutes)}m {remaining_seconds:.0f}s"
    else:
        hours = seconds // 3600
        remaining_minutes = (seconds % 3600) // 60
        return f"{int(hours)}h {int(remaining_minutes)}m"


# Import time after all other imports
import time