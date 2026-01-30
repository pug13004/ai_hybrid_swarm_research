#!/usr/bin/env python3
"""
Swarm Intelligence Training Framework
Research and implementation of swarm-based optimization for AI training
Including PSO, ACO, Firefly Algorithm, Bee Colony, and more
"""

import numpy as np
import random
import time
from typing import Dict, List, Any, Callable, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json
from datetime import datetime
from pathlib import Path

@dataclass
class SwarmAgent:
    """Individual agent in swarm intelligence"""
    id: int
    position: np.ndarray
    velocity: np.ndarray
    fitness: float
    best_position: np.ndarray
    best_fitness: float

class SwarmOptimizer(ABC):
    """Abstract base class for swarm optimization algorithms"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 swarm_size: int = 30, max_iter: int = 100):
        self.objective_func = objective_func
        self.bounds = bounds
        self.dim = len(bounds)
        self.swarm_size = swarm_size
        self.max_iter = max_iter
        self.agents: List[SwarmAgent] = []
        self.best_global_position: np.ndarray = np.zeros(len(bounds))
        self.best_global_fitness: float = float('inf')
        self.convergence_history: List[float] = []
        
    @abstractmethod
    def initialize_swarm(self):
        """Initialize the swarm of agents"""
        pass
    
    @abstractmethod
    def update_agents(self, iteration: int):
        """Update agent positions and velocities"""
        pass
    
    def evaluate_fitness(self, position: np.ndarray) -> float:
        """Evaluate fitness of a position"""
        return self.objective_func(position)
    
    def optimize(self) -> Dict[str, Any]:
        """Run the optimization process"""
        start_time = time.time()
        
        # Initialize swarm
        self.initialize_swarm()
        
        # Main optimization loop
        actual_iterations = 0
        for iteration in range(self.max_iter):
            actual_iterations = iteration + 1
            # Update agents
            self.update_agents(iteration)
            
            # Record convergence
            self.convergence_history.append(self.best_global_fitness)
            
            # Early stopping if converged
            if iteration > 10 and len(set(self.convergence_history[-10:])) == 1:
                break
        
        optimization_time = time.time() - start_time
        
        return {
            'best_position': self.best_global_position,
            'best_fitness': self.best_global_fitness,
            'iterations': actual_iterations,
            'convergence_history': self.convergence_history,
            'optimization_time': optimization_time,
            'final_swarm': [agent.__dict__ for agent in self.agents]
        }

class ParticleSwarmOptimizer(SwarmOptimizer):
    """Particle Swarm Optimization (PSO) - Kennedy & Eberhart 1995"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 swarm_size: int = 30, max_iter: int = 100,
                 w: float = 0.729, c1: float = 1.49445, c2: float = 1.49445):
        super().__init__(objective_func, bounds, swarm_size, max_iter)
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive parameter
        self.c2 = c2  # Social parameter
        
    def initialize_swarm(self):
        """Initialize particle swarm"""
        self.agents = []
        for i in range(self.swarm_size):
            # Random position within bounds
            position = np.array([random.uniform(b[0], b[1]) for b in self.bounds])
            
            # Random velocity
            velocity = np.array([random.uniform(-1, 1) for _ in range(self.dim)])
            
            # Evaluate fitness
            fitness = self.evaluate_fitness(position)
            
            agent = SwarmAgent(
                id=i,
                position=position,
                velocity=velocity,
                fitness=fitness,
                best_position=position.copy(),
                best_fitness=fitness
            )
            
            self.agents.append(agent)
            
            # Update global best
            if fitness < self.best_global_fitness:
                self.best_global_fitness = fitness
                self.best_global_position = position.copy()
    
    def update_agents(self, iteration: int):
        """Update particle positions and velocities"""
        r1 = random.random()
        r2 = random.random()
        
        for agent in self.agents:
            # Velocity update equation
            cognitive = self.c1 * r1 * (agent.best_position - agent.position)
            social = self.c2 * r2 * (self.best_global_position - agent.position)
            
            agent.velocity = self.w * agent.velocity + cognitive + social
            
            # Clip velocity
            max_velocity = 0.1 * (self.bounds[0][1] - self.bounds[0][0])
            agent.velocity = np.clip(agent.velocity, -max_velocity, max_velocity)
            
            # Position update
            agent.position = agent.position + agent.velocity
            
            # Clip position to bounds
            for i, (lower, upper) in enumerate(self.bounds):
                agent.position[i] = np.clip(agent.position[i], lower, upper)
            
            # Evaluate fitness
            agent.fitness = self.evaluate_fitness(agent.position)
            
            # Update personal best
            if agent.fitness < agent.best_fitness:
                agent.best_fitness = agent.fitness
                agent.best_position = agent.position.copy()
            
            # Update global best
            if agent.fitness < self.best_global_fitness:
                self.best_global_fitness = agent.fitness
                self.best_global_position = agent.position.copy()

class AntColonyOptimizer(SwarmOptimizer):
    """Ant Colony Optimization (ACO) - Dorigo 1992"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 swarm_size: int = 30, max_iter: int = 100,
                 alpha: float = 1.0, beta: float = 2.0, rho: float = 0.1, q0: float = 0.9):
        super().__init__(objective_func, bounds, swarm_size, max_iter)
        self.alpha = alpha  # Pheromone importance
        self.beta = beta  # Heuristic importance
        self.rho = rho  # Pheromone evaporation rate
        self.q0 = q0  # Exploration probability
        self.pheromone_trails = np.ones((swarm_size, swarm_size)) / swarm_size
        
    def initialize_swarm(self):
        """Initialize ant colony"""
        self.agents = []
        for i in range(self.swarm_size):
            position = np.array([random.uniform(b[0], b[1]) for b in self.bounds])
            fitness = self.evaluate_fitness(position)
            
            agent = SwarmAgent(
                id=i,
                position=position,
                velocity=np.zeros(self.dim),
                fitness=fitness,
                best_position=position.copy(),
                best_fitness=fitness
            )
            
            self.agents.append(agent)
            
            if fitness < self.best_global_fitness:
                self.best_global_fitness = fitness
                self.best_global_position = position.copy()
    
    def update_agents(self, iteration: int):
        """Update ant positions based on pheromone trails"""
        # Pheromone evaporation
        self.pheromone_trails *= (1 - self.rho)
        
        for agent in self.agents:
            # State transition rule
            if random.random() < self.q0:
                # Exploitation: follow strongest pheromone trail
                best_neighbor = min(self.agents, key=lambda a: a.fitness)
                direction = best_neighbor.position - agent.position
            else:
                # Exploration: biased random walk
                direction = np.random.randn(self.dim)
            
            # Update position
            step_size = 0.1 * (self.bounds[0][1] - self.bounds[0][0])
            agent.position = agent.position + step_size * direction
            
            # Clip to bounds
            for i, (lower, upper) in enumerate(self.bounds):
                agent.position[i] = np.clip(agent.position[i], lower, upper)
            
            # Evaluate fitness
            agent.fitness = self.evaluate_fitness(agent.position)
            
            # Update personal best
            if agent.fitness < agent.best_fitness:
                agent.best_fitness = agent.fitness
                agent.best_position = agent.position.copy()
                
                # Update pheromone trails
                for other_agent in self.agents:
                    distance = np.linalg.norm(agent.position - other_agent.position)
                    if distance < 1.0:
                        self.pheromone_trails[agent.id, other_agent.id] += 1.0 / (agent.fitness + 1e-6)
            
            # Update global best
            if agent.fitness < self.best_global_fitness:
                self.best_global_fitness = agent.fitness
                self.best_global_position = agent.position.copy()

class FireflyOptimizer(SwarmOptimizer):
    """Firefly Algorithm - Yang 2008"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 swarm_size: int = 30, max_iter: int = 100,
                 alpha: float = 0.2, beta0: float = 1.0, gamma: float = 1.0):
        super().__init__(objective_func, bounds, swarm_size, max_iter)
        self.alpha = alpha  # Randomization parameter
        self.beta0 = beta0  # Attractiveness at distance 0
        self.gamma = gamma  # Light absorption coefficient
        
    def initialize_swarm(self):
        """Initialize firefly swarm"""
        self.agents = []
        for i in range(self.swarm_size):
            position = np.array([random.uniform(b[0], b[1]) for b in self.bounds])
            fitness = self.evaluate_fitness(position)
            
            agent = SwarmAgent(
                id=i,
                position=position,
                velocity=np.zeros(self.dim),
                fitness=fitness,
                best_position=position.copy(),
                best_fitness=fitness
            )
            
            self.agents.append(agent)
            
            if fitness < self.best_global_fitness:
                self.best_global_fitness = fitness
                self.best_global_position = position.copy()
    
    def update_agents(self, iteration: int):
        """Update firefly positions based on attractiveness"""
        # Sort fireflies by brightness (fitness)
        self.agents.sort(key=lambda a: a.fitness)
        
        for i, firefly_i in enumerate(self.agents):
            for j, firefly_j in enumerate(self.agents):
                if firefly_j.fitness < firefly_i.fitness:
                    # Firefly i moves towards firefly j
                    distance = np.linalg.norm(firefly_i.position - firefly_j.position)
                    
                    # Attractiveness varies with distance
                    beta = self.beta0 * np.exp(-self.gamma * distance**2)
                    
                    # Movement equation
                    step = beta * (firefly_j.position - firefly_i.position) + \
                           self.alpha * np.random.randn(self.dim)
                    
                    firefly_i.position = firefly_i.position + step
                    
                    # Clip to bounds
                    for k, (lower, upper) in enumerate(self.bounds):
                        firefly_i.position[k] = np.clip(firefly_i.position[k], lower, upper)
            
            # Evaluate fitness after all movements
            firefly_i.fitness = self.evaluate_fitness(firefly_i.position)
            
            # Update personal best
            if firefly_i.fitness < firefly_i.best_fitness:
                firefly_i.best_fitness = firefly_i.fitness
                firefly_i.best_position = firefly_i.position.copy()
            
            # Update global best
            if firefly_i.fitness < self.best_global_fitness:
                self.best_global_fitness = firefly_i.fitness
                self.best_global_position = firefly_i.position.copy()

class ArtificialBeeColonyOptimizer(SwarmOptimizer):
    """Artificial Bee Colony (ABC) - Karaboga 2005"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 swarm_size: int = 30, max_iter: int = 100,
                 limit: int = 50):
        super().__init__(objective_func, bounds, swarm_size, max_iter)
        self.limit = limit  # Abandonment limit for solutions
        self.trial_counts = np.zeros(swarm_size)
        
    def initialize_swarm(self):
        """Initialize artificial bee colony"""
        self.agents = []
        for i in range(self.swarm_size):
            position = np.array([random.uniform(b[0], b[1]) for b in self.bounds])
            fitness = self.evaluate_fitness(position)
            
            agent = SwarmAgent(
                id=i,
                position=position,
                velocity=np.zeros(self.dim),
                fitness=fitness,
                best_position=position.copy(),
                best_fitness=fitness
            )
            
            self.agents.append(agent)
            
            if fitness < self.best_global_fitness:
                self.best_global_fitness = fitness
                self.best_global_position = position.copy()
    
    def update_agents(self, iteration: int):
        """Update bee colony positions"""
        n_employed = self.swarm_size // 2
        n_onlookers = self.swarm_size - n_employed
        
        # Employed bees phase
        for i in range(n_employed):
            # Select random partner
            partner_idx = random.randint(0, n_employed - 1)
            partner_idx = partner_idx if partner_idx != i else (partner_idx + 1) % n_employed
            
            # Generate new position
            phi = random.uniform(-1, 1)
            new_position = self.agents[i].position + phi * (
                self.agents[i].position - self.agents[partner_idx].position
            )
            
            # Clip to bounds
            for k, (lower, upper) in enumerate(self.bounds):
                new_position[k] = np.clip(new_position[k], lower, upper)
            
            # Evaluate
            new_fitness = self.evaluate_fitness(new_position)
            
            # Greedy selection
            if new_fitness < self.agents[i].fitness:
                self.agents[i].position = new_position
                self.agents[i].fitness = new_fitness
                self.agents[i].best_fitness = new_fitness
                self.agents[i].best_position = new_position.copy()
                self.trial_counts[i] = 0
            else:
                self.trial_counts[i] += 1
        
        # Onlooker bees phase
        fitness_values = np.array([self.agents[i].fitness for i in range(n_employed)])
        probabilities = 1.0 / (1.0 + fitness_values)
        probabilities /= probabilities.sum()
        
        for i in range(n_employed):
            # Select solution based on probability
            selected_idx = np.random.choice(n_employed, p=probabilities)
            
            # Generate new position (same as employed bees)
            phi = random.uniform(-1, 1)
            partner_idx = random.randint(0, n_employed - 1)
            new_position = self.agents[selected_idx].position + phi * (
                self.agents[selected_idx].position - self.agents[partner_idx].position
            )
            
            # Clip to bounds
            for k, (lower, upper) in enumerate(self.bounds):
                new_position[k] = np.clip(new_position[k], lower, upper)
            
            # Evaluate
            new_fitness = self.evaluate_fitness(new_position)
            
            # Greedy selection
            if new_fitness < self.agents[selected_idx].fitness:
                self.agents[selected_idx].position = new_position
                self.agents[selected_idx].fitness = new_fitness
                self.agents[selected_idx].best_fitness = new_fitness
                self.agents[selected_idx].best_position = new_position.copy()
                self.trial_counts[selected_idx] = 0
            else:
                self.trial_counts[selected_idx] += 1
        
        # Scout bees phase
        for i in range(self.swarm_size):
            if self.trial_counts[i] > self.limit:
                # Abandon solution and initialize new one
                new_position = np.array([random.uniform(b[0], b[1]) for b in self.bounds])
                new_fitness = self.evaluate_fitness(new_position)
                
                self.agents[i].position = new_position
                self.agents[i].fitness = new_fitness
                self.agents[i].best_fitness = new_fitness
                self.agents[i].best_position = new_position.copy()
                self.trial_counts[i] = 0
        
        # Update global best
        for agent in self.agents:
            if agent.fitness < self.best_global_fitness:
                self.best_global_fitness = agent.fitness
                self.best_global_position = agent.position.copy()

class SwarmIntelligenceFramework:
    """Framework for comparing and analyzing swarm intelligence algorithms"""
    
    def __init__(self):
        self.algorithms = {
            'PSO': ParticleSwarmOptimizer,
            'ACO': AntColonyOptimizer,
            'Firefly': FireflyOptimizer,
            'ABC': ArtificialBeeColonyOptimizer
        }
        self.results: Dict[str, Dict] = {}
        
    def run_experiment(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                     algorithm_name: str, swarm_size: int = 30, max_iter: int = 100,
                     n_trials: int = 5) -> Dict[str, Any]:
        """Run experiment with specific algorithm"""
        if algorithm_name not in self.algorithms:
            raise ValueError(f"Algorithm {algorithm_name} not found. Available: {list(self.algorithms.keys())}")
        
        algorithm_class = self.algorithms[algorithm_name]
        trial_results = []
        
        for trial in range(n_trials):
            optimizer = algorithm_class(objective_func, bounds, swarm_size, max_iter)
            result = optimizer.optimize()
            trial_results.append(result)
        
        # Aggregate results
        avg_fitness = np.mean([r['best_fitness'] for r in trial_results])
        std_fitness = np.std([r['best_fitness'] for r in trial_results])
        avg_iterations = np.mean([r['iterations'] for r in trial_results])
        avg_time = np.mean([r['optimization_time'] for r in trial_results])
        
        # Handle variable-length convergence histories
        convergence_rates = [r['convergence_history'] for r in trial_results]
        max_len = max(len(h) for h in convergence_rates)
        # Pad histories to same length
        padded_histories = []
        for h in convergence_rates:
            if h:
                padded = h + [h[-1]] * (max_len - len(h))
            else:
                padded = [0] * max_len
            padded_histories.append(padded)
        
        avg_convergence = np.mean(padded_histories, axis=0).tolist() if padded_histories else []
        
        # Convert trial results to JSON-serializable format
        serializable_trial_results = []
        for trial in trial_results:
            # Convert final swarm to serializable format
            serializable_swarm = []
            for agent_dict in trial['final_swarm']:
                serializable_agent = agent_dict.copy()
                serializable_agent['position'] = agent_dict['position'].tolist()
                serializable_agent['velocity'] = agent_dict['velocity'].tolist()
                serializable_agent['best_position'] = agent_dict['best_position'].tolist()
                serializable_swarm.append(serializable_agent)
            
            serializable_trial = {
                'best_position': trial['best_position'].tolist(),
                'best_fitness': float(trial['best_fitness']),
                'iterations': int(trial['iterations']),
                'convergence_history': trial['convergence_history'],
                'optimization_time': float(trial['optimization_time']),
                'final_swarm': serializable_swarm
            }
            serializable_trial_results.append(serializable_trial)
        
        return {
            'algorithm': algorithm_name,
            'objective_func': objective_func.__name__,
            'swarm_size': swarm_size,
            'max_iter': max_iter,
            'n_trials': n_trials,
            'best_fitness_overall': min([r['best_fitness'] for r in trial_results]),
            'avg_fitness': float(avg_fitness),
            'std_fitness': float(std_fitness),
            'avg_iterations': float(avg_iterations),
            'avg_optimization_time': float(avg_time),
            'convergence_history': avg_convergence,
            'trial_results': serializable_trial_results
        }
    
    def compare_algorithms(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                        swarm_size: int = 30, max_iter: int = 100, n_trials: int = 5) -> Dict[str, Any]:
        """Compare all swarm intelligence algorithms"""
        comparison_results = {}
        
        for algorithm_name in self.algorithms.keys():
            print(f"[EXPERIMENT] Running {algorithm_name}...")
            result = self.run_experiment(objective_func, bounds, algorithm_name, swarm_size, max_iter, n_trials)
            comparison_results[algorithm_name] = result
            self.results[algorithm_name] = result
        
        # Find best algorithm
        best_algorithm = min(comparison_results.items(), key=lambda x: x[1]['avg_fitness'])
        
        return {
            'comparison': comparison_results,
            'best_algorithm': best_algorithm[0],
            'best_fitness': best_algorithm[1]['avg_fitness'],
            'improvement_vs_second_best': self._calculate_improvement(comparison_results)
        }
    
    def _calculate_improvement(self, results: Dict[str, Dict]) -> Dict[str, float]:
        """Calculate improvement of best algorithm vs others"""
        sorted_results = sorted(results.items(), key=lambda x: x[1]['avg_fitness'])
        best_fitness = sorted_results[0][1]['avg_fitness']
        second_best_fitness = sorted_results[1][1]['avg_fitness']
        
        improvement = {
            'percent_improvement': ((second_best_fitness - best_fitness) / second_best_fitness) * 100,
            'absolute_improvement': second_best_fitness - best_fitness
        }
        
        return improvement
    
    def save_results(self, filename: str):
        """Save experimental results to file"""
        timestamp = int(datetime.now().timestamp())
        results_path = Path("swarm_intelligence_results")
        results_path.mkdir(exist_ok=True)
        
        full_path = results_path / f"{filename}_{timestamp}.json"
        
        with open(full_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"[SAVE] Results saved to: {full_path}")
        return full_path

# Test objective functions for benchmarking
def rastrigin_function(x: np.ndarray) -> float:
    """Rastrigin function - multimodal optimization benchmark"""
    n = len(x)
    return 10 * n + sum(x_i**2 - 10 * np.cos(2 * np.pi * x_i) for x_i in x)

def rosenbrock_function(x: np.ndarray) -> float:
    """Rosenbrock function - non-convex optimization benchmark"""
    return sum(100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2 for i in range(len(x)-1))

def sphere_function(x: np.ndarray) -> float:
    """Sphere function - simple convex optimization benchmark"""
    return sum(x_i**2 for x_i in x)

def ackley_function(x: np.ndarray) -> float:
    """Ackley function - multimodal with many local minima"""
    n = len(x)
    sum1 = sum(x_i**2 for x_i in x)
    sum2 = sum(np.cos(2 * np.pi * x_i) for x_i in x)
    return -20 * np.exp(-0.2 * np.sqrt(sum1/n)) - np.exp(sum2/n) + 20 + np.e

if __name__ == "__main__":
    print("SWARM INTELLIGENCE TRAINING FRAMEWORK")
    print("=" * 60)
    
    # Create framework
    framework = SwarmIntelligenceFramework()
    
    # Define test problems
    test_problems = [
        ('Rastrigin', rastrigin_function, [(-5.12, 5.12), (-5.12, 5.12)]),
        ('Rosenbrock', rosenbrock_function, [(-5, 10), (-5, 10)]),
        ('Sphere', sphere_function, [(-10, 10), (-10, 10)]),
        ('Ackley', ackley_function, [(-32, 32), (-32, 32)])
    ]
    
    # Run comparative experiments
    all_results = {}
    
    for problem_name, objective_func, bounds in test_problems:
        print(f"\n[PROBLEM] {problem_name}")
        print("-" * 40)
        
        result = framework.compare_algorithms(objective_func, bounds, swarm_size=30, max_iter=100, n_trials=3)
        all_results[problem_name] = result
        
        print(f"Best Algorithm: {result['best_algorithm']}")
        print(f"Best Fitness: {result['best_fitness']:.6f}")
        if result['improvement_vs_second_best']:
            print(f"Improvement vs 2nd best: {result['improvement_vs_second_best']['percent_improvement']:.2f}%")
    
    # Save comprehensive results
    comprehensive_results = {
        'timestamp': datetime.now().isoformat(),
        'test_problems': all_results,
        'summary': {
            'total_problems': len(test_problems),
            'algorithms_tested': list(framework.algorithms.keys()),
            'best_algorithm_per_problem': {k: v['best_algorithm'] for k, v in all_results.items()}
        }
    }
    
    results_path = Path("swarm_intelligence_results")
    results_path.mkdir(exist_ok=True)
    timestamp = int(datetime.now().timestamp())
    
    with open(results_path / f"comprehensive_swarm_results_{timestamp}.json", 'w') as f:
        json.dump(comprehensive_results, f, indent=2)
    
    print(f"\n[COMPLETE] Comprehensive results saved to: {results_path / f'comprehensive_swarm_results_{timestamp}.json'}")
    print("\nSwarm Intelligence Research Completed Successfully!")