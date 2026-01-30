"""
Configuration loading utilities for MathDiscoveryModelTrainer.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load configuration from JSON file."""
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Try relative path from script directory
        script_dir = Path(__file__).parent.parent
        config_file = script_dir / config_path
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    return config


def get_nested_config(config: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Get nested configuration using dot notation."""
    keys = path.split('.')
    current = config
    
    for key in keys:
        if key not in current:
            raise KeyError(f"Configuration path not found: {path}")
        current = current[key]
    
    return current


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate required configuration fields."""
    required_sections = [
        "agent_name",
        "global_config",
        "resources",
        "curriculum_versions",
        "policy"
    ]
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    # Validate policy subsections
    required_policies = [
        "feasibility_filter",
        "adaptive_resource_manager",
        "candidate_scorer",
        "progressive_size_policy"
    ]
    
    for policy in required_policies:
        if policy not in config["policy"]:
            raise ValueError(f"Missing required policy: {policy}")
    
    return True


def get_resource_limits(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract resource limits from configuration."""
    resources = config["resources"]
    policy = config["policy"]
    
    return {
        "gpu_memory_limit_gb": resources["gpu_memory_limit_gb"],
        "cpu_cores": resources["cpu_cores"],
        "ram_gb": resources["ram_gb"],
        "storage_gb": resources["storage_gb"],
        "vram_threshold_gb": policy["adaptive_resource_manager"]["vram_threshold_gb"],
        "max_flops": policy["feasibility_filter"]["max_estimated_flops"],
        "max_parameters": policy["feasibility_filter"]["max_parameter_count"],
        "max_memory_gb": policy["feasibility_filter"]["memory_estimate_vram_gb_max"]
    }


def get_curriculum_domains(config: Dict[str, Any], version: str = "v2") -> list:
    """Get curriculum domains for specified version."""
    if version not in config["curriculum_versions"]:
        raise ValueError(f"Unknown curriculum version: {version}")
    
    return config["curriculum_versions"][version]["domains"]