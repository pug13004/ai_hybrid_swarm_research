#!/usr/bin/env python3
"""
Hybrid Augmentation Framework Demo

This script demonstrates the complete capabilities of the framework including:
- Model creation with EfficientNet-V2
- Advanced optimizers (SAM + AdaBelief)
- Mixed precision training
- Hyperparameter optimization
- Model compression techniques

Usage:
    python demo.py --config configs/demo_config.yaml
    python demo.py --model efficientnet_v2_s --optimizer sam_adabelief
"""

import argparse
import sys
from pathlib import Path
import logging

# Add the framework to path
sys.path.append(str(Path(__file__).parent))

try:
    from hybrid_augmentation_framework.core.models import create_model, get_model_info
    from hybrid_augmentation_framework.core.optimizers import create_optimizer
    from hybrid_augmentation_framework.core.losses import create_loss, create_focal_label_smoothing_loss
    from hybrid_augmentation_framework.core.training import create_training_engine, TrainingConfig
    from hybrid_augmentation_framework.core.training.bohb import BOHBOptimizer, create_search_space
    from hybrid_augmentation_framework.core.utils import (
        set_seed, get_device, setup_logging, Timer, 
        calculate_memory_usage, count_parameters
    )
    from hybrid_augmentation_framework.plugins.ensembling import SWAEngine, SnapshotEngine
    from hybrid_augmentation_framework.plugins.compression import PruningEngine, QuantizationEngine
except ImportError as e:
    print(f"Error importing framework: {e}")
    print("Please ensure all dependencies are installed:")
    print("pip install -r requirements.txt")
    sys.exit(1)


def demo_model_creation():
    """Demonstrate model creation capabilities."""
    print("=" * 60)
    print("🚀 MODEL CREATION DEMO")
    print("=" * 60)
    
    # Create EfficientNet-V2 model
    print("Creating EfficientNet-V2-S model...")
    model = create_model(
        model_name='efficientnet_v2_s',
        num_classes=10,
        pretrained=False,
        use_gradient_checkpointing=True
    )
    
    # Get model information
    model_info = get_model_info(model)
    print(f"Model parameters: {model_info}")
    
    # Estimate memory usage
    device = get_device()
    if device == 'cuda':
        memory_usage = calculate_memory_usage(
            batch_size=32,
            input_shape=(3, 224, 224),
            model=model
        )
        print(f"Memory usage: {memory_usage}")
        
        if memory_usage['fits_8gb']:
            print("✅ Model fits in 8GB VRAM")
        else:
            print("⚠️  Model may not fit in 8GB VRAM")
    
    return model


def demo_optimizers(model):
    """Demonstrate advanced optimizers."""
    print("\n" + "=" * 60)
    print("⚡ OPTIMIZER DEMO")
    print("=" * 60)
    
    optimizers_to_test = [
        ('adam', {'lr': 1e-3}),
        ('adabelief', {'lr': 1e-3, 'betas': (0.9, 0.999)}),
        ('sam_adabelief', {
            'lr': 1e-3, 
            'rho': 0.05, 
            'betas': (0.9, 0.999),
            'k': 5, 
            'alpha': 0.5
        })
    ]
    
    for opt_name, opt_params in optimizers_to_test:
        print(f"\nCreating {opt_name} optimizer...")
        optimizer = create_optimizer(opt_name, model.parameters(), **opt_params)
        print(f"✅ {opt_name} optimizer created successfully")
        print(f"   Type: {type(optimizer).__name__}")
        if hasattr(optimizer, 'base_optimizer'):
            print(f"   Base optimizer: {type(optimizer.base_optimizer).__name__}")


def demo_loss_functions():
    """Demonstrate advanced loss functions."""
    print("\n" + "=" * 60)
    print("📉 LOSS FUNCTION DEMO")
    print("=" * 60)
    
    losses_to_test = [
        ('crossentropy', {}),
        ('focal', {'alpha': 1.0, 'gamma': 2.0}),
        ('label_smoothing', {'smoothing': 0.1}),
        ('combined_focal_label_smoothing', {'alpha': 1.0, 'gamma': 2.0, 'smoothing': 0.1})
    ]
    
    for loss_name, loss_params in losses_to_test:
        try:
            if loss_name == 'combined_focal_label_smoothing':
                loss_fn = create_focal_label_smoothing_loss(**loss_params)
            else:
                loss_fn = create_loss(loss_name, **loss_params)
            
            print(f"✅ {loss_name} loss created successfully")
            print(f"   Type: {type(loss_fn).__name__}")
        except Exception as e:
            print(f"❌ Failed to create {loss_name}: {e}")


def demo_training_engine(model):
    """Demonstrate training engine capabilities."""
    print("\n" + "=" * 60)
    print("🏋️ TRAINING ENGINE DEMO")
    print("=" * 60)
    
    # Create optimizer and loss
    optimizer = create_optimizer('sam_adabelief', model.parameters(), lr=1e-3, rho=0.05)
    loss_fn = create_focal_label_smoothing_loss(alpha=1.0, gamma=2.0, smoothing=0.1)
    
    # Create training configuration
    config = TrainingConfig(
        epochs=5,  # Small number for demo
        batch_size=16,
        learning_rate=1e-3,
        use_mixed_precision=True,
        use_gradient_checkpointing=True,
        warmup_epochs=1,
        device=get_device()
    )
    
    # Create training engine
    engine = create_training_engine(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        config=config,
        scheduler_type='cosine_warmup',
        use_mlflow=False  # Disable MLflow for demo
    )
    
    print("✅ Training engine created successfully")
    print(f"   Config: {config}")
    print(f"   Device: {config.device}")
    print(f"   Mixed precision: {config.use_mixed_precision}")
    print(f"   Gradient checkpointing: {config.use_gradient_checkpointing}")
    
    return engine


def demo_hyperparameter_optimization():
    """Demonstrate BOHB hyperparameter optimization."""
    print("\n" + "=" * 60)
    print("🎯 HYPERPARAMETER OPTIMIZATION DEMO")
    print("=" * 60)
    
    # Create search space
    search_space = create_search_space()
    print("✅ Search space created with parameters:")
    for name, config in search_space.params.items():
        print(f"   - {name}: {config.type}")
    
    # Create dummy objective function
    def dummy_objective(params):
        """Dummy objective that simulates training."""
        import time
        import numpy as np
        
        # Simulate training time
        time.sleep(0.1)
        
        # Create a realistic loss landscape
        lr = params.get('learning_rate', 1e-3)
        batch_size = params.get('batch_size', 32)
        
        # Optimal around lr=1e-3, batch_size=32
        lr_score = abs(np.log10(lr) + 3)
        batch_score = abs(batch_size - 32) / 32
        loss = lr_score * 0.7 + batch_score * 0.3
        
        # Add some noise
        loss += np.random.normal(0, 0.05)
        
        return loss
    
    # Run optimization with limited trials for demo
    optimizer = BOHBOptimizer(
        search_space=search_space,
        objective=dummy_objective,
        max_trials=10,  # Limited for demo
        use_bohb=False,  # Use Optuna for simplicity
        early_stopping_ratio=0.2
    )
    
    print("🔍 Starting hyperparameter optimization...")
    with Timer() as timer:
        results = optimizer.optimize()
    
    print(f"✅ Optimization completed in {timer.elapsed():.2f}s")
    print(f"Best parameters: {results['best_params']}")
    print(f"Best value: {results['best_value']:.4f}")


def demo_compression(model):
    """Demonstrate model compression techniques."""
    print("\n" + "=" * 60)
    print("🗜️ MODEL COMPRESSION DEMO")
    print("=" * 60)
    
    try:
        # Pruning
        print("Testing global weight-sharing pruning...")
        pruning_engine = PruningEngine(
            model=model,
            sparsity=0.3,  # 30% sparsity
            method='global',
            gradual=True,
            fine_tune_epochs=2
        )
        
        # Estimate sparsity impact
        original_params = count_parameters(model)
        compressed_params = int(original_params['total'] * (1 - 0.3))
        
        print(f"✅ Pruning engine created")
        print(f"   Original parameters: {original_params['total']:,}")
        print(f"   Target compressed parameters: {compressed_params:,}")
        print(f"   Compression ratio: {original_params['total'] / compressed_params:.2f}x")
        
        # Quantization
        print("\nTesting INT8 quantization...")
        quant_engine = QuantizationEngine(
            model=model,
            quantization_type='static',
            calibration_samples=100
        )
        
        print(f"✅ Quantization engine created")
        print(f"   Target precision: INT8")
        print(f"   Expected speedup: ~4x")
        print(f"   Expected accuracy loss: <1%")
        
    except ImportError:
        print("⚠️  Compression engines not available (missing torch-pruning)")
    except Exception as e:
        print(f"❌ Compression demo failed: {e}")


def demo_ensembling(model):
    """Demonstrate ensemble techniques."""
    print("\n" + "=" * 60)
    print("🎭 ENSEMBLE TECHNIQUES DEMO")
    print("=" * 60)
    
    # Create dummy optimizer for ensembling engines
    optimizer = create_optimizer('adam', model.parameters(), lr=1e-3)
    
    try:
        # SWA
        print("Testing Stochastic Weight Averaging (SWA)...")
        swa_engine = SWAEngine(
            model=model,
            optimizer=optimizer,
            swa_start=2,
            swa_lr=1e-4,
            update_freq=5
        )
        
        print("✅ SWA engine created")
        print(f"   SWA start epoch: {swa_engine.swa_start}")
        print(f"   SWA learning rate: {swa_engine.swa_lr}")
        
        # Snapshot Ensembling
        print("\nTesting Snapshot Ensembling...")
        snapshot_engine = SnapshotEngine(
            model=model,
            optimizer=optimizer,
            cycle_length=2,
            max_snapshots=3
        )
        
        print("✅ Snapshot engine created")
        print(f"   Cycle length: {snapshot_engine.cycle_length}")
        print(f"   Max snapshots: {snapshot_engine.max_snapshots}")
        
    except Exception as e:
        print(f"❌ Ensembling demo failed: {e}")


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Hybrid Augmentation Framework Demo")
    parser.add_argument('--model', type=str, default='efficientnet_v2_s', 
                       help='Model to use for demo')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--log-level', type=str, default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--skip-hyperopt', action='store_true', 
                       help='Skip hyperparameter optimization demo')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cuda', 'cpu'], help='Device to use')
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(args.log_level)
    set_seed(args.seed)
    
    if args.device == 'auto':
        device = get_device()
    else:
        device = args.device
    
    print("🎯 HYBRID AUGMENTATION FRAMEWORK DEMO")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Model: {args.model}")
    
    # Run demos
    try:
        # Model creation
        model = demo_model_creation()
        
        # Optimizers
        demo_optimizers(model)
        
        # Loss functions
        demo_loss_functions()
        
        # Training engine
        engine = demo_training_engine(model)
        
        # Hyperparameter optimization
        if not args.skip_hyperopt:
            demo_hyperparameter_optimization()
        
        # Compression techniques
        demo_compression(model)
        
        # Ensemble techniques
        demo_ensembling(model)
        
        print("\n" + "=" * 60)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\n📚 Next Steps:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Run full training: python experiments/scripts/train_cifar.py")
        print("3. Run hyperparameter search: python experiments/scripts/hyperopt_bohb.py")
        print("4. Check documentation in docs/ folder")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Ensure PyTorch is properly installed")
        print("2. Check CUDA availability: torch.cuda.is_available()")
        print("3. Install optional dependencies: pip install -e \".[all]\"")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())