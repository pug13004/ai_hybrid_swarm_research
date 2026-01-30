"""
Enhanced resource monitoring with Prefect integration for MathDiscoveryModelTrainer.
Provides continuous monitoring, adaptive scheduling, and resource-aware task execution.
"""

import json
import time
import asyncio
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List
import logging

import psutil
import prefect
from prefect import task, get_run_logger
from prefect.futures import Future

try:
    import torch
    import pynvml
    from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, nvmlDeviceGetTemperature
    NVIDIA_AVAILABLE = True
except ImportError:
    print("Warning: torch/pynvml not available, using CPU-only monitoring")
    torch = None
    pynvml = None
    NVIDIA_AVAILABLE = False

from utils.config_loader import load_config
from utils.pipeline_state import PipelineState


class ResourceAwareExperimentManager:
    """Manages experiment execution with adaptive resource monitoring."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.resource_config = config["policy"]["adaptive_resource_manager"]
        self.feasibility_config = config["policy"]["feasibility_filter"]
        
        self.vram_threshold_gb = self.resource_config["vram_threshold_gb"]
        self.shrink_factor = self.resource_config["shrink_factor"]
        self.poll_interval = self.resource_config["poll_interval_seconds"]
        self.vram_free_threshold = self.resource_config["vram_free_threshold_percent"]
        
        self.state_manager = PipelineState()
        self.monitoring_active = False
        self.monitor_thread = None
        
        # Initialize NVML if available
        self._init_nvidia()
    
    def _init_nvidia(self):
        """Initialize NVIDIA monitoring."""
        if NVIDIA_AVAILABLE and pynvml:
            try:
                nvmlInit()
                self.nvml_available = True
            except Exception as e:
                print(f"Failed to initialize NVML: {e}")
                self.nvml_available = False
        else:
            self.nvml_available = False
    
    def get_current_resources(self) -> Dict[str, Any]:
        """Get current resource state."""
        gpu_info = self._get_gpu_info()
        cpu_info = self._get_cpu_info()
        
        return {
            "timestamp": time.time(),
            "datetime": datetime.now().isoformat(),
            "gpu": gpu_info,
            "cpu": cpu_info,
            "actions": self._determine_actions(gpu_info, cpu_info)
        }
    
    def _get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information."""
        if not torch or not torch.cuda.is_available():
            return {"available": False, "reason": "CUDA not available"}
        
        try:
            device_id = torch.cuda.current_device()
            device_props = torch.cuda.get_device_properties(device_id)
            
            total_memory = device_props.total_memory
            allocated_memory = torch.cuda.memory_allocated(device_id)
            free_memory = total_memory - allocated_memory
            
            gpu_info = {
                "available": True,
                "device_id": device_id,
                "device_name": device_props.name,
                "total_memory_gb": total_memory / (1024**3),
                "allocated_memory_gb": allocated_memory / (1024**3),
                "free_memory_gb": free_memory / (1024**3),
                "free_memory_percent": (free_memory / total_memory) * 100,
                "utilization_percent": (allocated_memory / total_memory) * 100
            }
            
            # Add temperature and power info if NVML is available
            if self.nvml_available:
                try:
                    handle = nvmlDeviceGetHandleByIndex(device_id)
                    temp = nvmlDeviceGetTemperature(handle, nvmlDeviceGetTemperature.TEMPERATURE_GPU)
                    gpu_info["temperature_celsius"] = temp
                    
                    # Try to get power usage (may not be available on all GPUs)
                    try:
                        power = nvmlDeviceGetPowerUsage(handle)
                        gpu_info["power_usage_watts"] = power / 1000.0  # Convert mW to W
                    except:
                        pass
                        
                except Exception as e:
                    print(f"NVML query failed: {e}")
            
            return gpu_info
            
        except Exception as e:
            return {"available": False, "error": str(e)}
    
    def _get_cpu_info(self) -> Dict[str, Any]:
        """Get CPU information."""
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        cpu_info = {
            "cpu_percent": cpu_percent,
            "cpu_count": psutil.cpu_count(),
            "memory_total_gb": memory.total / (1024**3),
            "memory_available_gb": memory.available / (1024**3),
            "memory_used_gb": memory.used / (1024**3),
            "memory_percent": memory.percent,
            "load_average": psutil.getloadavg() if hasattr(psutil, 'getloadavg') else None
        }
        
        return cpu_info
    
    def _determine_actions(self, gpu_info: Dict[str, Any], cpu_info: Dict[str, Any]) -> Dict[str, Any]:
        """Determine resource management actions."""
        actions = {
            "shrink_batch_size": False,
            "offload_to_colab": False,
            "reduce_model_complexity": False,
            "enable_gradient_checkpointing": False,
            "shrink_factor": self.shrink_factor
        }
        
        # GPU-based actions
        if gpu_info.get("available", False):
            if gpu_info["free_memory_percent"] < self.vram_free_threshold:
                actions["shrink_batch_size"] = True
                actions["enable_gradient_checkpointing"] = True
            
            if gpu_info.get("temperature_celsius", 0) > 85:
                actions["shrink_batch_size"] = True
                actions["reduce_model_complexity"] = True
            
            if gpu_info["free_memory_percent"] < 5:
                actions["offload_to_colab"] = True
        else:
            # No GPU available
            actions["offload_to_colab"] = True
        
        # CPU-based actions
        if cpu_info["memory_percent"] > 90:
            actions["shrink_batch_size"] = True
            actions["reduce_model_complexity"] = True
        
        if cpu_info["cpu_percent"] > 95:
            actions["reduce_model_complexity"] = True
        
        return actions
    
    def estimate_experiment_resources(self, experiment_config: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate resource requirements for an experiment."""
        base_config = experiment_config.get("base_model", "resnet18_light")
        batch_size = experiment_config.get("batch_size", 32)
        sequence_length = experiment_config.get("sequence_length", 512)
        
        # Base memory estimates (rough estimates for different model types)
        model_memory_requirements = {
            "resnet18_light": {"base_mb": 200, "per_batch_mb": 15},
            "efficientnet_lite0": {"base_mb": 300, "per_batch_mb": 20},
            "tiny_vit": {"base_mb": 250, "per_batch_mb": 25},
            "bert_base_uncased": {"base_mb": 400, "per_batch_mb": 30},
            "wav2vec2_base": {"base_mb": 350, "per_batch_mb": 25}
        }
        
        model_reqs = model_memory_requirements.get(base_config, {"base_mb": 300, "per_batch_mb": 20})
        
        estimated_memory_mb = model_reqs["base_mb"] + (batch_size * model_reqs["per_batch_mb"])
        
        # Adjust for sequence length (for transformers)
        if "bert" in base_config or "wav2vec" in base_config:
            estimated_memory_mb *= (sequence_length / 512)
        
        # Add gradient memory (roughly same as forward pass)
        estimated_memory_mb *= 2
        
        # FLOPS estimation (very rough)
        flops_estimates = {
            "resnet18_light": 1.8e9,
            "efficientnet_lite0": 3.9e9,
            "tiny_vit": 2.5e9,
            "bert_base_uncased": 5.5e9,
            "wav2vec2_base": 4.8e9
        }
        
        estimated_flops = flops_estimates.get(base_config, 3.0e9) * batch_size
        
        return {
            "estimated_memory_gb": estimated_memory_mb / 1024,
            "estimated_flops": estimated_flops,
            "feasibility": {
                "memory_ok": estimated_memory_mb / 1024 <= self.feasibility_config["memory_estimate_vram_gb_max"],
                "flops_ok": estimated_flops <= self.feasibility_config["max_estimated_flops"],
                "recommended_batch_size": min(batch_size, 
                    int(self.feasibility_config["memory_estimate_vram_gb_max"] * 1024 / model_reqs["per_batch_mb"]))
            }
        }
    
    def start_continuous_monitoring(self):
        """Start continuous resource monitoring in background thread."""
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_continuous_monitoring(self):
        """Stop continuous monitoring."""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
    
    def _monitoring_loop(self):
        """Background monitoring loop."""
        signal_file = Path(self.resource_config.get("signal_file", "resource_signal.json"))
        
        while self.monitoring_active:
            try:
                resource_state = self.get_current_resources()
                
                # Save to state manager
                self.state_manager.add_resource_snapshot(resource_state)
                
                # Write signal file for other processes
                with open(signal_file, 'w') as f:
                    json.dump(resource_state, f, indent=2, default=str)
                
                # Log status
                gpu_available = resource_state["gpu"].get("available", False)
                if gpu_available:
                    logger_msg = (f"Resources - GPU: {resource_state['gpu']['free_memory_gb']:.2f}GB free "
                                f"({resource_state['gpu']['free_memory_percent']:.1f}%), "
                                f"Temp: {resource_state['gpu'].get('temperature_celsius', 'N/A')}°C, "
                                f"CPU: {resource_state['cpu']['cpu_percent']:.1f}%, "
                                f"RAM: {resource_state['cpu']['memory_percent']:.1f}%")
                else:
                    logger_msg = (f"Resources - GPU: N/A, "
                                f"CPU: {resource_state['cpu']['cpu_percent']:.1f}%, "
                                f"RAM: {resource_state['cpu']['memory_percent']:.1f}%")
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] {logger_msg}")
                
                time.sleep(self.poll_interval)
                
            except Exception as e:
                print(f"Monitoring error: {e}")
                time.sleep(self.poll_interval)
    
    def adapt_experiment_config(self, base_config: Dict[str, Any], resource_state: Dict[str, Any]) -> Dict[str, Any]:
        """Adapt experiment configuration based on current resources."""
        adapted_config = base_config.copy()
        actions = resource_state.get("actions", {})
        
        if actions.get("shrink_batch_size", False):
            current_batch = adapted_config.get("batch_size", 32)
            new_batch = max(4, int(current_batch * actions["shrink_factor"]))
            adapted_config["batch_size"] = new_batch
            adapted_config["gradient_accumulation_steps"] = adapted_config.get("gradient_accumulation_steps", 1) * \
                                                         int(current_batch / new_batch)
        
        if actions.get("enable_gradient_checkpointing", False):
            adapted_config["gradient_checkpointing"] = True
        
        if actions.get("reduce_model_complexity", False):
            # Reduce model depth or width
            adapted_config["reduce_model_complexity"] = True
            adapted_config["model_depth_reduction"] = 0.8
            adapted_config["model_width_reduction"] = 0.8
        
        # Always use mixed precision for efficiency
        adapted_config["mixed_precision"] = True
        adapted_config["use_accelerate"] = True
        
        return adapted_config
    
    async def execute_resource_aware_experiment(
        self,
        experiment_func: Callable,
        experiment_config: Dict[str, Any],
        timeout_seconds: int = 3600
    ) -> Dict[str, Any]:
        """Execute experiment with continuous resource monitoring and adaptation."""
        logger = get_run_logger()
        
        # Start monitoring if not already active
        self.start_continuous_monitoring()
        
        try:
            # Get current resources
            resource_state = self.get_current_resources()
            
            # Estimate experiment resources
            resource_estimate = self.estimate_experiment_resources(experiment_config)
            logger.info(f"Experiment resource estimate: {resource_estimate}")
            
            # Check feasibility
            if not resource_estimate["feasibility"]["memory_ok"]:
                logger.warning("Experiment may exceed memory limits, applying adaptations")
            
            # Adapt configuration based on current resources
            adapted_config = self.adapt_experiment_config(experiment_config, resource_state)
            logger.info(f"Adapted configuration: {adapted_config}")
            
            # Execute experiment with timeout and monitoring
            start_time = time.time()
            
            try:
                result = await asyncio.wait_for(
                    experiment_func(**adapted_config),
                    timeout=timeout_seconds
                )
                
                execution_time = time.time() - start_time
                
                return {
                    "success": True,
                    "result": result,
                    "execution_time_seconds": execution_time,
                    "resource_state_start": resource_state,
                    "resource_state_end": self.get_current_resources(),
                    "config_original": experiment_config,
                    "config_adapted": adapted_config,
                    "resource_estimate": resource_estimate
                }
                
            except asyncio.TimeoutError:
                return {
                    "success": False,
                    "error": "Experiment timed out",
                    "execution_time_seconds": time.time() - start_time,
                    "resource_state_start": resource_state,
                    "config_adapted": adapted_config,
                    "resource_estimate": resource_estimate
                }
            
            except MemoryError as e:
                logger.error(f"Memory error during experiment: {e}")
                # Try with reduced batch size
                if adapted_config.get("batch_size", 32) > 4:
                    logger.info("Retrying with reduced batch size")
                    reduced_config = adapted_config.copy()
                    reduced_config["batch_size"] = max(4, adapted_config["batch_size"] // 2)
                    return await self.execute_resource_aware_experiment(
                        experiment_func, reduced_config, timeout_seconds
                    )
                else:
                    return {
                        "success": False,
                        "error": f"Memory error even with minimal batch size: {e}",
                        "execution_time_seconds": time.time() - start_time
                    }
            
        except Exception as e:
            logger.error(f"Experiment execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "execution_time_seconds": time.time() - start_time
            }


@task(
    retries=2,
    retry_delay_seconds=60,
    persist_result=True
)
async def monitor_resources_with_prefect(config: Dict[str, Any]) -> Dict[str, Any]:
    """Prefect task for resource monitoring."""
    logger = get_run_logger()
    
    try:
        manager = ResourceAwareExperimentManager(config)
        resource_state = manager.get_current_resources()
        
        logger.info(f"Resource monitoring: GPU={resource_state['gpu'].get('free_memory_gb', 'N/A')}GB, "
                   f"CPU={resource_state['cpu']['cpu_percent']}%, RAM={resource_state['cpu']['memory_percent']}%")
        
        return resource_state
        
    except Exception as e:
        logger.error(f"Resource monitoring failed: {e}")
        raise


@task(
    retries=1,
    retry_delay_seconds=30
)
async def execute_experiment_task(
    experiment_config: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Prefect task for executing resource-aware experiments."""
    logger = get_run_logger()
    
    try:
        manager = ResourceAwareExperimentManager(config)
        
        # Dummy experiment function for now
        async def dummy_experiment(**kwargs):
            await asyncio.sleep(5)  # Simulate work
            return {"accuracy": 0.85, "loss": 0.32, "metrics": {"precision": 0.88, "recall": 0.82}}
        
        result = await manager.execute_resource_aware_experiment(
            dummy_experiment, experiment_config
        )
        
        logger.info(f"Experiment completed: {result['success']}")
        return result
        
    except Exception as e:
        logger.error(f"Experiment task failed: {e}")
        raise


# Singleton instance for global use
_global_manager = None

def get_resource_manager(config: Optional[Dict[str, Any]] = None) -> ResourceAwareExperimentManager:
    """Get global resource manager instance."""
    global _global_manager
    
    if _global_manager is None:
        if config is None:
            config = load_config("config.json")
        _global_manager = ResourceAwareExperimentManager(config)
    
    return _global_manager