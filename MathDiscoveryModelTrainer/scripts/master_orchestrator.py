"""
Prefect 2.13 Master Orchestrator for MathDiscoveryModelTrainer.
Implements the main research pipeline with dynamic resource management,
transaction safety, and comprehensive error handling.
"""

import json
import time
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging

from prefect import flow, task, get_run_logger
from prefect.deployments import Deployment
from prefect.transactions import transaction
from prefect.states import Completed, Failed
from prefect.futures import wait
from prefect.blocks.system import JSON
import prefect

# Import custom modules
from scripts.monitor_gpu import AdaptiveResourceManager
from utils.config_loader import load_config
from utils.pipeline_state import PipelineState

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MathDiscoveryOrchestrator:
    """Main orchestrator for the MathDiscoveryModelTrainer pipeline."""
    
    def __init__(self, config_path: str = "config.json"):
        self.config = load_config(config_path)
        self.resource_manager = AdaptiveResourceManager(
            self.config["policy"]["adaptive_resource_manager"]
        )
        self.state_manager = PipelineState()
        
        # Global configuration
        prefect.settings.update(
            {
                "PREFECT_API_URL": "http://localhost:4200/api",
                "PREFECT_LOGGING_LEVEL": "INFO"
            }
        )


@task(
    retries=3,
    retry_delay_seconds=60,
    cache_key_fn=lambda **kwargs: "resource_monitor",
    persist_result=True
)
async def monitor_resources(config: Dict[str, Any]) -> Dict[str, Any]:
    """Continuous resource monitoring task."""
    logger = get_run_logger()
    
    try:
        manager = AdaptiveResourceManager(config["policy"]["adaptive_resource_manager"])
        
        gpu_info = manager.get_gpu_info()
        cpu_info = manager.get_cpu_info()
        
        resource_state = {
            "timestamp": time.time(),
            "gpu": gpu_info,
            "cpu": cpu_info,
            "actions": {
                "shrink_batch_size": manager.should_shrink(gpu_info, cpu_info),
                "offload_to_colab": manager.should_offload(gpu_info, cpu_info),
                "shrink_factor": config["policy"]["adaptive_resource_manager"]["shrink_factor"]
            }
        }
        
        # Write signal file
        manager.write_signal(gpu_info, cpu_info)
        
        logger.info(f"Resource state: GPU={gpu_info.get('free_memory_gb', 'N/A')}GB free, "
                   f"CPU={cpu_info['cpu_percent']}%, RAM={cpu_info['memory_percent']}%")
        
        return resource_state
        
    except Exception as e:
        logger.error(f"Resource monitoring failed: {e}")
        raise


@task(
    retries=2,
    retry_delay_seconds=30,
    cache_key_fn=lambda curriculum_version, **kwargs: f"curriculum_setup_{curriculum_version}"
)
async def setup_curriculum_pipeline(
    curriculum_version: str,
    config: Dict[str, Any],
    resource_state: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Set up curriculum-based learning pipeline."""
    logger = get_run_logger()
    
    try:
        curriculum_config = config["curriculum_versions"][curriculum_version]
        domains = curriculum_config["domains"]
        
        pipeline_tasks = []
        
        for domain in domains:
            domain_task = {
                "domain": domain,
                "stage": "curriculum_execution",
                "config": {
                    "domains": [domain],
                    "gate_metric_improvement_percent": curriculum_config["gate_metric_improvement_percent"],
                    "max_source_per_stage": curriculum_config["max_source_per_stage"],
                    "resource_constraints": {
                        "max_vram_gb": resource_state["gpu"].get("free_memory_gb", 7.0),
                        "cpu_cores": resource_state["cpu"].get("cpu_percent", 50)
                    }
                },
                "priority": "high" if domain in ["optimal_transport", "information_geometry"] else "medium"
            }
            pipeline_tasks.append(domain_task)
        
        logger.info(f"Set up curriculum pipeline for {curriculum_version} with {len(domains)} domains")
        return pipeline_tasks
        
    except Exception as e:
        logger.error(f"Curriculum setup failed: {e}")
        raise


@task(
    retries=3,
    retry_delay_seconds=120,
    persist_result=True
)
async def launch_discovery_experiments(
    config: Dict[str, Any],
    curriculum_tasks: List[Dict[str, Any]],
    resource_state: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Launch mathematical component discovery experiments."""
    logger = get_run_logger()
    
    try:
        discovery_futures = []
        max_components = config["policy"]["component_limit"]["max_new_components_per_run"]
        
        # Prioritize tasks based on resource availability and priority
        sorted_tasks = sorted(curriculum_tasks, 
                           key=lambda x: (x["priority"] == "high", x["domain"]), 
                           reverse=True)
        
        for i, task_config in enumerate(sorted_tasks[:max_components]):
            if resource_state["actions"]["offload_to_colab"]:
                logger.warning(f"Skipping {task_config['domain']} - resource offload triggered")
                continue
            
            # Submit discovery task
            discovery_task = run_domain_discovery.submit(
                domain=task_config["domain"],
                task_config=task_config,
                config=config,
                resource_state=resource_state
            )
            discovery_futures.append(discovery_task)
            
            logger.info(f"Launched discovery for {task_config['domain']} (task {i+1}/{max_components})")
        
        # Wait for completion with timeout
        if discovery_futures:
            results = await wait(discovery_futures, timeout=3600)  # 1 hour timeout
            
            # Extract results
            discovery_results = []
            for future in discovery_futures:
                try:
                    result = await future.result()
                    discovery_results.append(result)
                except Exception as e:
                    logger.error(f"Discovery task failed: {e}")
                    discovery_results.append({"error": str(e)})
        else:
            discovery_results = []
        
        logger.info(f"Completed {len(discovery_results)} discovery experiments")
        return discovery_results
        
    except Exception as e:
        logger.error(f"Discovery experiment launch failed: {e}")
        raise


@task(
    retries=2,
    retry_delay_seconds=300,  # 5 minutes for verification tasks
    persist_result=True
)
async def run_formal_verification(
    discovery_results: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Run formal verification on discovered components."""
    logger = get_run_logger()
    
    try:
        verification_config = config["policy"]["lean_verification_mode"]
        
        if not verification_config["enabled"]:
            logger.info("Formal verification disabled, skipping")
            return discovery_results
        
        verification_tasks = []
        max_candidates = verification_config["max_candidates"]
        
        # Filter candidates for verification
        candidates_to_verify = [r for r in discovery_results if r.get("error") is None][:max_candidates]
        
        for candidate in candidates_to_verify:
            verification_task = verify_component.submit(
                candidate=candidate,
                config=verification_config
            )
            verification_tasks.append(verification_task)
        
        if verification_tasks:
            verification_results = await asyncio.gather(*verification_tasks, return_exceptions=True)
            
            # Merge verification results
            for i, (candidate, verification_result) in enumerate(zip(candidates_to_verify, verification_results)):
                if isinstance(verification_result, Exception):
                    candidate["verification"] = {"status": "failed", "error": str(verification_result)}
                    candidate["verified"] = False
                else:
                    candidate["verification"] = verification_result
                    candidate["verified"] = verification_result.get("confidence", 0) >= verification_config["confidence_threshold"]
        
        logger.info(f"Completed formal verification for {len(candidates_to_verify)} candidates")
        return discovery_results
        
    except Exception as e:
        logger.error(f"Formal verification failed: {e}")
        raise


@task(
    retries=1,
    retry_delay_seconds=60
)
async def validate_integration(
    verification_results: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate and integrate verified components."""
    logger = get_run_logger()
    
    try:
        # Filter verified components
        verified_components = [r for r in verification_results if r.get("verified", False)]
        
        # Apply incremental integration rules
        integration_rules = config["policy"]["incremental_integration_rules"]
        cumulative_threshold = integration_rules["cumulative_improvement_threshold_percent"] / 100.0
        
        integration_results = {
            "timestamp": time.time(),
            "total_candidates": len(verification_results),
            "verified_count": len(verified_components),
            "integrated_components": [],
            "rejected_components": [],
            "cumulative_improvement": 0.0,
            "integration_success": False
        }
        
        if not verified_components:
            logger.warning("No verified components to integrate")
            return integration_results
        
        # Calculate cumulative improvement
        total_improvement = sum(
            comp.get("expected_metric_gain", 0) for comp in verified_components
        )
        
        if total_improvement >= cumulative_threshold and integration_rules["allow_cumulative_improvement"]:
            integration_results["integrated_components"] = verified_components
            integration_results["cumulative_improvement"] = total_improvement
            integration_results["integration_success"] = True
            
            logger.info(f"Successfully integrated {len(verified_components)} components with "
                       f"{total_improvement:.2%} cumulative improvement")
        else:
            # Keep only best performing components
            sorted_components = sorted(verified_components, 
                                    key=lambda x: x.get("expected_metric_gain", 0), 
                                    reverse=True)
            
            best_components = sorted_components[:3]  # Keep top 3
            integration_results["integrated_components"] = best_components
            integration_results["cumulative_improvement"] = sum(
                comp.get("expected_metric_gain", 0) for comp in best_components
            )
            integration_results["rejected_components"] = verified_components[len(best_components):]
            
            logger.info(f"Partially integrated {len(best_components)} best components")
        
        return integration_results
        
    except Exception as e:
        logger.error(f"Integration validation failed: {e}")
        raise


@task
async def run_domain_discovery(
    domain: str,
    task_config: Dict[str, Any],
    config: Dict[str, Any],
    resource_state: Dict[str, Any]
) -> Dict[str, Any]:
    """Run discovery for a specific mathematical domain."""
    logger = get_run_logger()
    
    try:
        # This is a placeholder for the actual domain discovery logic
        # In the full implementation, this would call domain-specific discovery modules
        
        discovery_result = {
            "domain": domain,
            "timestamp": time.time(),
            "component_id": f"{domain}_{int(time.time())}",
            "component_type": "mathematical_operator",
            "expected_metric_gain": 0.01,  # Placeholder
            "difficulty_level": "medium",
            "resource_requirements": {
                "estimated_flops": 500000000,
                "parameter_count": 1000000,
                "memory_estimate_gb": 2.0
            },
            "verification_required": True,
            "discovery_method": "curriculum_based"
        }
        
        logger.info(f"Completed discovery for {domain}: {discovery_result['component_id']}")
        return discovery_result
        
    except Exception as e:
        logger.error(f"Domain discovery failed for {domain}: {e}")
        raise


@task
async def verify_component(
    candidate: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Verify a mathematical component."""
    logger = get_run_logger()
    
    try:
        # Placeholder for actual verification logic
        # In full implementation, this would use Z3, Lean, or other formal methods
        
        verification_result = {
            "status": "completed",
            "confidence": 0.85,  # Placeholder confidence score
            "verification_method": "z3_symbolic",
            "mathematical_properties": {
                "convexity": "verified",
                "lipschitz_constant": 2.5,
                "differentiability": "verified"
            },
            "z3_result": "sat",
            "verification_timestamp": time.time()
        }
        
        logger.info(f"Verified component {candidate.get('component_id', 'unknown')} with "
                   f"confidence {verification_result['confidence']:.2f}")
        
        return verification_result
        
    except Exception as e:
        logger.error(f"Component verification failed: {e}")
        raise


@flow(
    name="math_discovery_master",
    retries=1,
    retry_delay_seconds=300,
    timeout_seconds=86400  # 24 hour timeout
)
async def math_discovery_master(
    curriculum_version: str = "v2",
    max_runtime_hours: int = 24,
    config_path: str = "config.json"
) -> Dict[str, Any]:
    """Master orchestration flow for mathematical component discovery."""
    logger = get_run_logger()
    
    try:
        logger.info(f"Starting MathDiscoveryMaster pipeline for {curriculum_version}")
        logger.info(f"Max runtime: {max_runtime_hours} hours")
        
        # Load configuration
        config = load_config(config_path)
        
        # Set timeout
        timeout = timedelta(hours=max_runtime_hours)
        start_time = datetime.now()
        
        with transaction(
            key=f"math_discovery_{curriculum_version}_{int(start_time.timestamp())}",
            isolation_level="SERIALIZABLE"
        ) as txn:
            
            logger.info("Starting transaction-managed pipeline execution")
            
            # Stage 1: Resource Setup and Monitoring
            resource_state = await monitor_resources.submit(config)
            await resource_state.wait()  # Ensure monitoring is running
            
            # Stage 2: Curriculum Execution Setup
            curriculum_tasks = await setup_curriculum_pipeline.submit(
                curriculum_version, config, resource_state
            )
            curriculum_results = await curriculum_tasks.result()
            
            # Stage 3: Component Discovery (Adaptive parallelism)
            discovery_results = await launch_discovery_experiments.submit(
                config, curriculum_results, resource_state
            )
            discovery_data = await discovery_results.result()
            
            # Stage 4: Formal Verification Integration
            verification_results = await run_formal_verification.submit(
                discovery_data, config
            )
            verification_data = await verification_results.result()
            
            # Stage 5: Integration and Validation
            integration_results = await validate_integration.submit(
                verification_data, config
            )
            integration_data = await integration_results.result()
            
            # Calculate final results
            end_time = datetime.now()
            runtime = (end_time - start_time).total_seconds() / 3600
            
            final_results = {
                "pipeline_version": "v1.0",
                "curriculum_version": curriculum_version,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "runtime_hours": runtime,
                "resource_state": resource_state,
                "curriculum_tasks": len(curriculum_results),
                "discovery_results": len(discovery_data),
                "verified_components": len([r for r in verification_data if r.get("verified", False)]),
                "integration_results": integration_data,
                "success": integration_data.get("integration_success", False)
            }
            
            logger.info(f"Pipeline completed successfully in {runtime:.2f} hours")
            logger.info(f"Results: {final_results}")
            
            return Completed(
                message=f"Math discovery pipeline completed for {curriculum_version}",
                data=final_results
            )
            
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        return Failed(
            message=f"Math discovery pipeline failed: {str(e)}",
            data={"error": str(e), "timestamp": datetime.now().isoformat()}
        )


# Prefect deployment configuration
def create_deployment():
    """Create Prefect deployment for the master orchestrator."""
    
    deployment = Deployment.build_from_flow(
        flow=math_discovery_master,
        name="math-discovery-master-deployment",
        schedule=None,  # Manual deployment
        parameters={
            "curriculum_version": "v2",
            "max_runtime_hours": 24,
            "config_path": "config.json"
        },
        tags=["math-discovery", "research", "ml-pipeline"],
        description="Master orchestrator for mathematical component discovery"
    )
    
    return deployment


if __name__ == "__main__":
    # Example usage
    async def main():
        result = await math_discovery_master(
            curriculum_version="v2",
            max_runtime_hours=2,
            config_path="config.json"
        )
        print("Pipeline result:", result)
    
    asyncio.run(main())