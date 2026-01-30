"""
BOHB Hyperparameter optimization with Optuna/ASHA fallback.

Implements Bayesian Optimization with Hyperband (BOHB) for efficient
hyperparameter search within free-tier GPU constraints.
"""

import optuna
import torch
import numpy as np
from typing import Dict, Any, Callable, Optional, List, Union
from dataclasses import dataclass
import logging
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import hpbandster.core.result as hpres
    import hpbandster.optimizers as hpo
    import hpbandster.core.nameserver as hpns
    from hpbandster.core.worker import Worker
    HPBANDSTER_AVAILABLE = True
except ImportError:
    HPBANDSTER_AVAILABLE = False
    logging.warning("HPBandSter not available, falling back to Optuna-only mode")


@dataclass
class HyperparameterConfig:
    """Configuration for hyperparameter search."""
    name: str
    type: str  # 'categorical', 'uniform', 'loguniform', 'int', 'discrete_uniform'
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[List] = None
    step: Optional[float] = None
    log: bool = False


class HyperparameterSpace:
    """Manages hyperparameter search space definition."""
    
    def __init__(self):
        self.params = {}
    
    def add_categorical(self, name: str, choices: List) -> 'HyperparameterSpace':
        """Add categorical parameter."""
        self.params[name] = HyperparameterConfig(
            name=name, type='categorical', choices=choices
        )
        return self
    
    def add_uniform(self, name: str, low: float, high: float) -> 'HyperparameterSpace':
        """Add uniform continuous parameter."""
        self.params[name] = HyperparameterConfig(
            name=name, type='uniform', low=low, high=high
        )
        return self
    
    def add_loguniform(self, name: str, low: float, high: float) -> 'HyperparameterSpace':
        """Add log-uniform parameter."""
        self.params[name] = HyperparameterConfig(
            name=name, type='loguniform', low=low, high=high, log=True
        )
        return self
    
    def add_int(self, name: str, low: int, high: int) -> 'HyperparameterSpace':
        """Add integer parameter."""
        self.params[name] = HyperparameterConfig(
            name=name, type='int', low=float(low), high=float(high)
        )
        return self
    
    def add_discrete_uniform(self, name: str, low: float, high: float, step: float) -> 'HyperparameterSpace':
        """Add discrete uniform parameter."""
        self.params[name] = HyperparameterConfig(
            name=name, type='discrete_uniform', low=low, high=high, step=step
        )
        return self
    
    def get_optuna_suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Get parameter suggestions for Optuna trial."""
        params = {}
        for name, config in self.params.items():
            if config.type == 'categorical':
                params[name] = trial.suggest_categorical(name, config.choices)
            elif config.type == 'uniform':
                params[name] = trial.suggest_uniform(name, config.low, config.high)
            elif config.type == 'loguniform':
                params[name] = trial.suggest_loguniform(name, config.low, config.high)
            elif config.type == 'int':
                params[name] = trial.suggest_int(name, int(config.low), int(config.high))
            elif config.type == 'discrete_uniform':
                params[name] = trial.suggest_discrete_uniform(name, config.low, config.high, config.step)
        return params
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default parameter values."""
        params = {}
        for name, config in self.params.items():
            if config.type == 'categorical':
                params[name] = config.choices[0]
            elif config.type == 'uniform' or config.type == 'loguniform':
                params[name] = (config.low + config.high) / 2
            elif config.type == 'int':
                params[name] = int((config.low + config.high) / 2)
            elif config.type == 'discrete_uniform':
                params[name] = config.low
        return params


class BOHBOptimizer:
    """
    BOHB optimizer with Optuna fallback.
    
    Combines Bayesian optimization with Hyperband efficiency for
    fast convergence to optimal hyperparameters.
    """
    
    def __init__(
        self,
        search_space: HyperparameterSpace,
        objective: Callable[[Dict[str, Any]], float],
        direction: str = 'minimize',
        max_trials: int = 30,
        timeout: Optional[float] = None,
        n_jobs: int = 1,
        use_bohb: bool = True,
        early_stopping_ratio: float = 0.1,
        min_resource: Optional[int] = None,
        max_resource: Optional[int] = None,
        reduction_factor: int = 3,
        **kwargs
    ):
        """
        Initialize BOHB optimizer.
        
        Args:
            search_space: Hyperparameter search space
            objective: Objective function to minimize/maximize
            direction: 'minimize' or 'maximize'
            max_trials: Maximum number of trials
            timeout: Maximum time in seconds
            n_jobs: Number of parallel trials
            use_bohb: Whether to use BOHB or fall back to Optuna TPE
            early_stopping_ratio: Ratio for early stopping (ASHA)
            min_resource: Minimum resource allocation
            max_resource: Maximum resource allocation
            reduction_factor: Hyperband reduction factor
        """
        self.search_space = search_space
        self.objective = objective
        self.direction = direction
        self.max_trials = max_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.use_bohb = use_bohb and HPBANDSTER_AVAILABLE
        self.early_stopping_ratio = early_stopping_ratio
        self.min_resource = min_resource
        self.max_resource = max_resource
        self.reduction_factor = reduction_factor
        
        self.best_params = None
        self.best_value = None
        self.study = None
        self.results = []
        
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
    
    def optimize(self) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.
        
        Returns:
            Dictionary with best parameters and results
        """
        start_time = time.time()
        
        if self.use_bohb:
            self.logger.info("Using BOHB optimizer")
            result = self._optimize_bohb()
        else:
            self.logger.info("Using Optuna TPE optimizer")
            result = self._optimize_optuna()
        
        elapsed_time = time.time() - start_time
        result['optimization_time'] = elapsed_time
        result['total_trials'] = len(self.results)
        
        self.logger.info(f"Optimization completed in {elapsed_time:.2f}s")
        self.logger.info(f"Best value: {self.best_value}")
        self.logger.info(f"Best parameters: {self.best_params}")
        
        return result
    
    def _optimize_optuna(self) -> Dict[str, Any]:
        """Optimize using Optuna with TPE sampler and ASHA pruner."""
        # Create study
        self.study = optuna.create_study(
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.HyperbandPruner(
                min_resource=self.min_resource or 1,
                max_resource=self.max_resource or 100,
                reduction_factor=self.reduction_factor
            )
        )
        
        # Objective with early stopping
        def objective_with_pruning(trial):
            params = self.search_space.get_optuna_suggest(trial)
            
            # Add intermediate values for pruning
            if callable(getattr(self.objective, '__self__', None)):
                # If objective is a method, we need to handle differently
                value = self.objective(params)
                trial.report(value, step=1)
            else:
                value = self.objective(params)
                trial.report(value, step=1)
            
            # Check if trial should be pruned
            if trial.should_prune():
                raise optuna.TrialPruned()
            
            return value
        
        # Optimize
        self.study.optimize(
            objective_with_pruning,
            n_trials=self.max_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs
        )
        
        # Get best results
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value
        self.results = self._collect_optuna_results()
        
        return {
            'best_params': self.best_params,
            'best_value': self.best_value,
            'study': self.study,
            'results': self.results
        }
    
    def _optimize_bohb(self) -> Dict[str, Any]:
        """Optimize using BOHB."""
        if not HPBANDSTER_AVAILABLE:
            raise ImportError("HPBandSter is required for BOHB optimization")
        
        # Create BOHB worker
        worker = BOHBWorker(
            objective=self.objective,
            search_space=self.search_space
        )
        
        # Start nameserver
        ns = hpns.NameServer(run_id='bohb_optimization', host='127.0.0.1', port=None)
        ns.start()
        
        # Start worker
        worker.run(background=True)
        
        # Create optimizer
        bohb = hpo.BOHB(
            configspace=worker.get_configspace(),
            run_id='bohb_optimization',
            nameserver='127.0.0.1',
            nameserver_port=ns.port,
            min_budget=self.min_resource or 1,
            max_budget=self.max_resource or 100
        )
        
        # Run optimization
        res = bohb.run(
            n_iterations=self.max_trials,
            min_n_workers=self.n_jobs
        )
        
        # Shutdown
        bohb.shutdown(shutdown_workers=True)
        ns.shutdown()
        
        # Process results
        best_config = res.get_best_config()
        best_loss = res.get_incumbent()
        
        self.best_params = best_config
        self.best_value = -best_loss if self.direction == 'maximize' else best_loss
        self.results = self._collect_bohb_results(res)
        
        return {
            'best_params': self.best_params,
            'best_value': self.best_value,
            'results': self.results
        }
    
    def _collect_optuna_results(self) -> List[Dict]:
        """Collect results from Optuna study."""
        results = []
        for trial in self.study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                results.append({
                    'params': trial.params,
                    'value': trial.value,
                    'trial_number': trial.number,
                    'state': trial.state.name
                })
        return results
    
    def _collect_bohb_results(self, result: hpres.Result) -> List[Dict]:
        """Collect results from BOHB run."""
        results = []
        for run_id, run_key in result.data.items():
            for config in result.data[run_id].keys():
                results.append({
                    'params': result.data[run_id][config]['config'],
                    'value': result.data[run_id][config]['loss'],
                    'budget': result.data[run_id][config]['budget']
                })
        return results
    
    def save_results(self, filepath: Union[str, Path]):
        """Save optimization results to file."""
        filepath = Path(filepath)
        data = {
            'best_params': self.best_params,
            'best_value': self.best_value,
            'results': self.results,
            'search_space': {name: config.__dict__ for name, config in self.search_space.params.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.logger.info(f"Results saved to {filepath}")
    
    def load_results(self, filepath: Union[str, Path]):
        """Load optimization results from file."""
        filepath = Path(filepath)
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.best_params = data['best_params']
        self.best_value = data['best_value']
        self.results = data['results']
        
        self.logger.info(f"Results loaded from {filepath}")


class BOHBWorker(Worker):
    """Worker class for BOHB optimization."""
    
    def __init__(self, objective: Callable, search_space: HyperparameterSpace, **kwargs):
        super().__init__(**kwargs)
        self.objective = objective
        self.search_space = search_space
    
    def compute(self, config: Dict, budget: float, **kwargs) -> Dict:
        """Compute objective for given configuration and budget."""
        # Add budget to config for adaptive resource allocation
        config_with_budget = config.copy()
        config_with_budget['budget'] = budget
        
        # Compute objective
        value = self.objective(config_with_budget)
        
        return {'loss': value, 'info': {'budget': budget}}
    
    def get_configspace(self):
        """Get ConfigSpace object for BOHB."""
        try:
            import ConfigSpace as cs
            import ConfigSpace.hyperparameters as csh
        except ImportError:
            raise ImportError("ConfigSpace is required for BOHB")
        
        configspace = cs.ConfigurationSpace()
        
        for name, config in self.search_space.params.items():
            if config.type == 'categorical':
                hp = csh.CategoricalHyperparameter(name, choices=config.choices)
            elif config.type == 'uniform':
                hp = csh.UniformFloatHyperparameter(name, lower=config.low, upper=config.high)
            elif config.type == 'loguniform':
                hp = csh.UniformFloatHyperparameter(name, lower=config.low, upper=config.high, log=True)
            elif config.type == 'int':
                hp = csh.UniformIntegerHyperparameter(name, lower=int(config.low), upper=int(config.high))
            elif config.type == 'discrete_uniform':
                hp = csh.UniformFloatHyperparameter(
                    name, lower=config.low, upper=config.high, q=config.step
                )
            
            configspace.add_hyperparameter(hp)
        
        return configspace


def create_search_space() -> HyperparameterSpace:
    """Create a default search space for deep learning experiments."""
    space = HyperparameterSpace()
    
    # Model parameters
    space.add_categorical('model', ['efficientnet_v2_s', 'efficientnet_v2_m', 'ghostnet_100'])
    space.add_categorical('pretrained', [True, False])
    
    # Training parameters
    space.add_loguniform('learning_rate', 1e-5, 1e-1)
    space.add_loguniform('weight_decay', 1e-6, 1e-2)
    space.add_categorical('optimizer', ['adam', 'sgd', 'adabelief', 'sam_adabelief'])
    space.add_categorical('loss', ['crossentropy', 'focal', 'label_smoothing'])
    
    # Data augmentation
    space.add_uniform('mixup_alpha', 0.0, 0.4)
    space.add_uniform('cutmix_alpha', 0.0, 1.0)
    space.add_uniform('auto_augment_prob', 0.0, 1.0)
    
    # Regularization
    space.add_uniform('dropout_rate', 0.0, 0.5)
    space.add_uniform('label_smoothing', 0.0, 0.2)
    
    # Training schedule
    space.add_int('batch_size', 16, 64)
    space.add_int('epochs', 50, 200)
    space.add_int('warmup_epochs', 0, 10)
    
    # Advanced techniques
    space.add_categorical('use_sam', [True, False])
    space.add_uniform('sam_rho', 0.01, 0.2)
    space.add_categorical('use_swa', [True, False])
    space.add_int('swa_start', 10, 50)
    
    return space


def create_efficient_search_space() -> HyperparameterSpace:
    """Create a more compact search space for limited resources."""
    space = HyperparameterSpace()
    
    # Focus on key parameters
    space.add_loguniform('learning_rate', 1e-4, 1e-2)
    space.add_loguniform('weight_decay', 1e-5, 1e-3)
    space.add_categorical('optimizer', ['adam', 'sam_adabelief'])
    space.add_categorical('loss', ['crossentropy', 'focal'])
    space.add_int('batch_size', 16, 32)
    space.add_uniform('mixup_alpha', 0.0, 0.3)
    space.add_categorical('use_sam', [True, False])
    space.add_uniform('sam_rho', 0.05, 0.15)
    
    return space


# Example usage
if __name__ == "__main__":
    # Example objective function
    def dummy_objective(params):
        """Dummy objective for testing."""
        # Simulate training time
        time.sleep(0.1)
        
        # Dummy loss based on learning rate (optimal around 1e-3)
        lr = params.get('learning_rate', 1e-3)
        loss = abs(np.log10(lr) + 3) + np.random.normal(0, 0.1)
        
        return loss
    
    # Create search space
    space = create_efficient_search_space()
    
    # Run optimization
    optimizer = BOHBOptimizer(
        search_space=space,
        objective=dummy_objective,
        max_trials=20,
        use_bohb=False  # Use Optuna for simplicity
    )
    
    results = optimizer.optimize()
    print(f"Best parameters: {results['best_params']}")
    print(f"Best value: {results['best_value']}")
    
    # Save results
    optimizer.save_results("optimization_results.json")