"""
Adaptive GPU resource monitoring for MathDiscoveryModelTrainer.
Continuously monitors VRAM, CPU load and temperature, writes signal file.
"""

import json
import time
import psutil
import argparse
from pathlib import Path
from typing import Dict, Any

torch = None
pynvml = None

try:
    import torch
except ImportError:
    print("Warning: torch not available, using CPU-only monitoring")

try:
    import pynvml
    from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, nvmlDeviceGetTemperature
except ImportError:
    print("Warning: pynvml not available, using CPU-only monitoring")


class AdaptiveResourceManager:
    def __init__(self, config: Dict[str, Any]):
        self.vram_threshold_gb = config.get("vram_threshold_gb", 7.0)
        self.poll_interval_seconds = config.get("poll_interval_seconds", 3)
        self.shrink_factor = config.get("shrink_factor", 0.9)
        self.signal_file = Path(config.get("signal_file", "resource_signal.json"))
        self.vram_free_threshold_percent = config.get("vram_free_threshold_percent", 15)
        self.offload_flag = config.get("offload_to_colab_flag", "offload_to_colab")
        
        if pynvml is not None:
            try:
                nvmlInit()
            except Exception as e:
                print(f"Failed to initialize NVML: {e}")
                globals()['pynvml'] = None
    
    def get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU memory and temperature info."""
        if not torch or not torch.cuda.is_available():
            return {"available": False}
        
        try:
            device_id = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(device_id).total_memory
            allocated_memory = torch.cuda.memory_allocated(device_id)
            free_memory = total_memory - allocated_memory
            
            gpu_info = {
                "available": True,
                "total_memory_gb": total_memory / (1024**3),
                "allocated_memory_gb": allocated_memory / (1024**3),
                "free_memory_gb": free_memory / (1024**3),
                "free_memory_percent": (free_memory / total_memory) * 100
            }
            
            if pynvml is not None:
                handle = nvmlDeviceGetHandleByIndex(device_id)
                memory_info = nvmlDeviceGetMemoryInfo(handle)
                try:
                    temperature = nvmlDeviceGetTemperature(handle, nvmlDeviceGetTemperature.TEMPERATURE_GPU)
                    gpu_info["temperature_celsius"] = temperature
                except Exception:
                    gpu_info["temperature_celsius"] = None
            
            return gpu_info
            
        except Exception as e:
            print(f"Error getting GPU info: {e}")
            return {"available": False, "error": str(e)}
    
    def get_cpu_info(self) -> Dict[str, Any]:
        """Get CPU utilization info."""
        return {
            "cpu_percent": psutil.cpu_percent(interval=1),
            "memory_percent": psutil.virtual_memory().percent,
            "available_memory_gb": psutil.virtual_memory().available / (1024**3)
        }
    
    def should_shrink(self, gpu_info: Dict[str, Any], cpu_info: Dict[str, Any]) -> bool:
        """Determine if batch size should be shrunk."""
        if gpu_info.get("available", False):
            if gpu_info["free_memory_percent"] < self.vram_free_threshold_percent:
                return True
            if gpu_info.get("temperature_celsius", 0) > 85:
                return True
        
        if cpu_info["memory_percent"] > 90:
            return True
            
        return False
    
    def should_offload(self, gpu_info: Dict[str, Any], cpu_info: Dict[str, Any]) -> bool:
        """Determine if should offload to Colab."""
        if not gpu_info.get("available", False):
            return True
        
        if gpu_info["free_memory_percent"] < 5:
            return True
            
        return False
    
    def write_signal(self, gpu_info: Dict[str, Any], cpu_info: Dict[str, Any]):
        """Write resource signal file."""
        signal = {
            "timestamp": time.time(),
            "gpu": gpu_info,
            "cpu": cpu_info,
            "actions": {
                "shrink_batch_size": self.should_shrink(gpu_info, cpu_info),
                "offload_to_colab": self.should_offload(gpu_info, cpu_info),
                "shrink_factor": self.shrink_factor
            }
        }
        
        with open(self.signal_file, 'w') as f:
            json.dump(signal, f, indent=2)
    
    def monitor_loop(self):
        """Main monitoring loop."""
        print(f"Starting adaptive resource monitoring (interval: {self.poll_interval_seconds}s)")
        print(f"VRAM threshold: {self.vram_threshold_gb}GB, Signal file: {self.signal_file}")
        
        try:
            while True:
                gpu_info = self.get_gpu_info()
                cpu_info = self.get_cpu_info()
                
                self.write_signal(gpu_info, cpu_info)
                
                # Print status
                if gpu_info.get("available", False):
                    print(f"GPU: {gpu_info['free_memory_gb']:.2f}GB free ({gpu_info['free_memory_percent']:.1f}%), "
                          f"Temp: {gpu_info.get('temperature_celsius', 'N/A')}°C, "
                          f"CPU: {cpu_info['cpu_percent']:.1f}%, RAM: {cpu_info['memory_percent']:.1f}%")
                else:
                    print(f"GPU: N/A, CPU: {cpu_info['cpu_percent']:.1f}%, RAM: {cpu_info['memory_percent']:.1f}%")
                
                time.sleep(self.poll_interval_seconds)
                
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
        except Exception as e:
            print(f"Monitoring error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Adaptive GPU resource monitoring")
    parser.add_argument("--config", help="JSON config file or path in config (e.g., policy.adaptive_resource_manager)")
    args = parser.parse_args()
    
    # Default config
    config = {
        "vram_threshold_gb": 7.0,
        "poll_interval_seconds": 3,
        "shrink_factor": 0.9,
        "signal_file": "resource_signal.json",
        "vram_free_threshold_percent": 15,
        "offload_to_colab_flag": "offload_to_colab"
    }
    
    # Load config if provided
    if args.config:
        try:
            if args.config.endswith('.json'):
                with open(args.config, 'r') as f:
                    config.update(json.load(f))
            else:
                # Assume it's a path to main config
                main_config_path = Path("../config.json")
                if main_config_path.exists():
                    with open(main_config_path, 'r') as f:
                        main_config = json.load(f)
                    
                    # Navigate to nested config
                    keys = args.config.split('.')
                    current = main_config
                    for key in keys:
                        current = current[key]
                    config.update(current)
        except Exception as e:
            print(f"Failed to load config: {e}, using defaults")
    
    manager = AdaptiveResourceManager(config)
    manager.monitor_loop()


if __name__ == "__main__":
    main()