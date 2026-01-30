"""
Pipeline state management for MathDiscoveryModelTrainer.
Handles persistent state, checkpointing, and recovery.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import hashlib
import pickle


class PipelineState:
    """Manages pipeline state with persistence and recovery capabilities."""
    
    def __init__(self, state_dir: str = "knowledge_base"):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(exist_ok=True)
        
        self.current_state = {
            "pipeline_id": None,
            "start_time": None,
            "current_stage": None,
            "completed_stages": [],
            "failed_stages": [],
            "stage_data": {},
            "resource_snapshots": [],
            "checkpoint_data": {},
            "run_metadata": {}
        }
        
        self.load_latest_state()
    
    def generate_pipeline_id(self, curriculum_version: str) -> str:
        """Generate unique pipeline ID."""
        timestamp = int(time.time())
        version_hash = hashlib.md5(curriculum_version.encode()).hexdigest()[:8]
        pipeline_id = f"math_discovery_{version_hash}_{timestamp}"
        
        self.current_state["pipeline_id"] = pipeline_id
        self.current_state["start_time"] = datetime.now().isoformat()
        
        return pipeline_id
    
    def save_state(self) -> str:
        """Save current state to file."""
        if not self.current_state["pipeline_id"]:
            raise ValueError("No pipeline ID set. Call generate_pipeline_id() first.")
        
        state_file = self.state_dir / f"pipeline_state_{self.current_state['pipeline_id']}.json"
        
        with open(state_file, 'w') as f:
            json.dump(self.current_state, f, indent=2, default=str)
        
        return str(state_file)
    
    def load_latest_state(self) -> Optional[Dict[str, Any]]:
        """Load the most recent state file."""
        state_files = list(self.state_dir.glob("pipeline_state_*.json"))
        
        if not state_files:
            return None
        
        # Get most recent file
        latest_file = max(state_files, key=lambda x: x.stat().st_mtime)
        
        try:
            with open(latest_file, 'r') as f:
                loaded_state = json.load(f)
            
            self.current_state.update(loaded_state)
            return loaded_state
            
        except Exception as e:
            print(f"Failed to load state file {latest_file}: {e}")
            return None
    
    def update_stage(self, stage_name: str, status: str, data: Optional[Dict[str, Any]] = None):
        """Update stage status and data."""
        self.current_state["current_stage"] = stage_name
        
        if status == "completed":
            if stage_name not in self.current_state["completed_stages"]:
                self.current_state["completed_stages"].append(stage_name)
            # Remove from failed stages if present
            if stage_name in self.current_state["failed_stages"]:
                self.current_state["failed_stages"].remove(stage_name)
        
        elif status == "failed":
            if stage_name not in self.current_state["failed_stages"]:
                self.current_state["failed_stages"].append(stage_name)
            # Remove from completed stages if present
            if stage_name in self.current_state["completed_stages"]:
                self.current_state["completed_stages"].remove(stage_name)
        
        # Store stage data
        if data:
            self.current_state["stage_data"][stage_name] = {
                "status": status,
                "timestamp": datetime.now().isoformat(),
                "data": data
            }
        
        # Save state
        self.save_state()
    
    def add_resource_snapshot(self, resource_data: Dict[str, Any]):
        """Add resource monitoring snapshot."""
        snapshot = {
            "timestamp": time.time(),
            "datetime": datetime.now().isoformat(),
            "data": resource_data
        }
        
        self.current_state["resource_snapshots"].append(snapshot)
        
        # Keep only last 100 snapshots to prevent memory growth
        if len(self.current_state["resource_snapshots"]) > 100:
            self.current_state["resource_snapshots"] = self.current_state["resource_snapshots"][-100:]
        
        self.save_state()
    
    def create_checkpoint(self, checkpoint_name: str, data: Any) -> str:
        """Create a checkpoint with arbitrary data."""
        checkpoint_file = self.state_dir / f"checkpoint_{checkpoint_name}_{int(time.time())}.pkl"
        
        try:
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(data, f)
            
            self.current_state["checkpoint_data"][checkpoint_name] = {
                "file": str(checkpoint_file),
                "timestamp": datetime.now().isoformat()
            }
            
            self.save_state()
            return str(checkpoint_file)
            
        except Exception as e:
            raise RuntimeError(f"Failed to create checkpoint {checkpoint_name}: {e}")
    
    def load_checkpoint(self, checkpoint_name: str) -> Any:
        """Load checkpoint data."""
        if checkpoint_name not in self.current_state["checkpoint_data"]:
            raise KeyError(f"Checkpoint not found: {checkpoint_name}")
        
        checkpoint_file = Path(self.current_state["checkpoint_data"][checkpoint_name]["file"])
        
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_file}")
        
        try:
            with open(checkpoint_file, 'rb') as f:
                data = pickle.load(f)
            return data
            
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint {checkpoint_name}: {e}")
    
    def get_stage_data(self, stage_name: str) -> Optional[Dict[str, Any]]:
        """Get data for a specific stage."""
        return self.current_state["stage_data"].get(stage_name)
    
    def is_stage_completed(self, stage_name: str) -> bool:
        """Check if stage is completed."""
        return stage_name in self.current_state["completed_stages"]
    
    def is_stage_failed(self, stage_name: str) -> bool:
        """Check if stage has failed."""
        return stage_name in self.current_state["failed_stages"]
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get pipeline progress summary."""
        total_stages = len(self.current_state["completed_stages"]) + \
                      len(self.current_state["failed_stages"]) + \
                      (1 if self.current_state["current_stage"] else 0)
        
        completed_stages = len(self.current_state["completed_stages"])
        failed_stages = len(self.current_state["failed_stages"])
        
        return {
            "pipeline_id": self.current_state["pipeline_id"],
            "start_time": self.current_state["start_time"],
            "current_stage": self.current_state["current_stage"],
            "total_stages": total_stages,
            "completed_stages": completed_stages,
            "failed_stages": failed_stages,
            "progress_percent": (completed_stages / total_stages * 100) if total_stages > 0 else 0,
            "resource_snapshots_count": len(self.current_state["resource_snapshots"]),
            "checkpoints_count": len(self.current_state["checkpoint_data"])
        }
    
    def cleanup_old_states(self, keep_count: int = 10):
        """Clean up old pipeline state files, keeping only the most recent."""
        state_files = list(self.state_dir.glob("pipeline_state_*.json"))
        
        if len(state_files) <= keep_count:
            return
        
        # Sort by modification time (newest first)
        state_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Delete old files
        for old_file in state_files[keep_count:]:
            try:
                old_file.unlink()
                print(f"Deleted old state file: {old_file}")
            except Exception as e:
                print(f"Failed to delete {old_file}: {e}")
        
        # Clean up old checkpoints
        checkpoint_files = list(self.state_dir.glob("checkpoint_*.pkl"))
        if len(checkpoint_files) > keep_count * 2:  # Keep more checkpoints than states
            checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            for old_file in checkpoint_files[keep_count * 2:]:
                try:
                    old_file.unlink()
                    print(f"Deleted old checkpoint: {old_file}")
                except Exception as e:
                    print(f"Failed to delete {old_file}: {e}")
    
    def export_results(self, export_path: str) -> str:
        """Export pipeline results for analysis."""
        export_data = {
            "pipeline_info": {
                "id": self.current_state["pipeline_id"],
                "start_time": self.current_state["start_time"],
                "current_stage": self.current_state["current_stage"]
            },
            "progress": self.get_progress_summary(),
            "completed_stages": {
                stage: self.current_state["stage_data"][stage]
                for stage in self.current_state["completed_stages"]
            },
            "failed_stages": {
                stage: self.current_state["stage_data"][stage]
                for stage in self.current_state["failed_stages"]
            },
            "resource_statistics": self._calculate_resource_stats(),
            "export_timestamp": datetime.now().isoformat()
        }
        
        export_file = Path(export_path)
        export_file.parent.mkdir(exist_ok=True)
        
        with open(export_file, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return str(export_file)
    
    def _calculate_resource_stats(self) -> Dict[str, Any]:
        """Calculate resource usage statistics."""
        if not self.current_state["resource_snapshots"]:
            return {}
        
        snapshots = self.current_state["resource_snapshots"]
        
        # Extract GPU memory stats
        gpu_memory_values = []
        cpu_usage_values = []
        
        for snapshot in snapshots:
            gpu_data = snapshot["data"].get("gpu", {})
            cpu_data = snapshot["data"].get("cpu", {})
            
            if gpu_data.get("available", False):
                gpu_memory_values.append(gpu_data.get("free_memory_gb", 0))
            
            cpu_usage_values.append(cpu_data.get("cpu_percent", 0))
        
        stats = {}
        
        if gpu_memory_values:
            stats["gpu_memory"] = {
                "min_free_gb": min(gpu_memory_values),
                "max_free_gb": max(gpu_memory_values),
                "avg_free_gb": sum(gpu_memory_values) / len(gpu_memory_values),
                "snapshots_count": len(gpu_memory_values)
            }
        
        if cpu_usage_values:
            stats["cpu"] = {
                "min_usage_percent": min(cpu_usage_values),
                "max_usage_percent": max(cpu_usage_values),
                "avg_usage_percent": sum(cpu_usage_values) / len(cpu_usage_values),
                "snapshots_count": len(cpu_usage_values)
            }
        
        return stats