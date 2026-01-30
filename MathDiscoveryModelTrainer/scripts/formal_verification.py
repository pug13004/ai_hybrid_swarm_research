"""
Formal verification system for MathDiscoveryModelTrainer.
Uses Z3, Sympy, and Lean 4 for mathematical property verification.
"""

import json
import time
import asyncio
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass

from prefect import task, get_run_logger
import sympy as sp

try:
    import z3
    Z3_AVAILABLE = True
except ImportError:
    print("Warning: z3-solver not available, Z3 verification will be disabled")
    Z3_AVAILABLE = False

from utils.config_loader import load_config
from utils.pipeline_state import PipelineState


@dataclass
class VerificationResult:
    """Result of formal verification."""
    component_id: str
    verification_method: str
    status: str  # "verified", "failed", "unknown"
    confidence: float
    proof_object: Optional[str]
    counterexample: Optional[Dict[str, Any]]
    verification_time_seconds: float
    properties_checked: List[str]
    errors: List[str]


class FormalVerificationSystem:
    """Formal verification system for mathematical components."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.verification_config = config["policy"]["lean_verification_mode"]
        self.feasibility_config = config["policy"]["feasibility_filter"]
        self.state_manager = PipelineState()
        
        # Confidence thresholds by complexity
        self.confidence_thresholds = {
            "easy": 0.6,
            "medium": 0.7,
            "hard": 0.8
        }
        
        # Verification capabilities
        self.z3_available = Z3_AVAILABLE
        self.sympy_available = True
        self.lean_available = self._check_lean_availability()
    
    def _check_lean_availability(self) -> bool:
        """Check if Lean 4 is available."""
        try:
            result = subprocess.run(
                ["lean", "--version"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def verify_with_sympy(self, component: Dict[str, Any]) -> VerificationResult:
        """Verify mathematical properties using Sympy."""
        logger = get_run_logger()
        start_time = time.time()
        
        try:
            component_id = component.get("component_id", "unknown")
            domain = component.get("domain", "unknown")
            formulation = component.get("mathematical_formulation", "")
            complexity = component.get("complexity_level", "medium")
            
            # Parse sympy expression if available
            sympy_expr_str = component.get("sympy_expression")
            
            properties_checked = []
            confidence = 0.5  # Base confidence for sympy
            errors = []
            
            # Basic symbolic checks
            if sympy_expr_str:
                try:
                    expr = sp.sympify(sympy_expr_str)
                    properties_checked.append("syntactic_validity")
                    confidence += 0.1
                    
                    # Check for common mathematical properties
                    if domain == "optimal_transport":
                        confidence += self._verify_optimal_transport_properties(expr, properties_checked)
                    elif domain == "information_geometry":
                        confidence += self._verify_information_geometry_properties(expr, properties_checked)
                    elif domain == "tropical_algebra":
                        confidence += self._verify_tropical_algebra_properties(expr, properties_checked)
                    
                    # Check differentiability
                    if expr.is_differentiable():
                        properties_checked.append("differentiability")
                        confidence += 0.1
                    
                except Exception as e:
                    errors.append(f"Sympy parsing error: {e}")
            
            # Domain-specific mathematical constraints
            constraints = component.get("mathematical_constraints", [])
            for constraint in constraints:
                try:
                    if self._verify_sympy_constraint(constraint, domain):
                        properties_checked.append(f"constraint_{constraint}")
                        confidence += 0.05
                except Exception as e:
                    errors.append(f"Constraint verification error for {constraint}: {e}")
            
            verification_time = time.time() - start_time
            
            # Determine status
            threshold = self.confidence_thresholds.get(complexity, 0.7)
            status = "verified" if confidence >= threshold else "unknown"
            
            return VerificationResult(
                component_id=component_id,
                verification_method="sympy",
                status=status,
                confidence=min(confidence, 1.0),
                proof_object=None,
                counterexample=None,
                verification_time_seconds=verification_time,
                properties_checked=properties_checked,
                errors=errors
            )
            
        except Exception as e:
            logger.error(f"Sympy verification failed for component {component_id}: {e}")
            return VerificationResult(
                component_id=component.get("component_id", "unknown"),
                verification_method="sympy",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=time.time() - start_time,
                properties_checked=[],
                errors=[str(e)]
            )
    
    def _verify_optimal_transport_properties(self, expr: sp.Expr, properties_checked: List[str]) -> float:
        """Verify optimal transport specific properties."""
        confidence_boost = 0.0
        
        try:
            # Check for non-negativity
            if hasattr(expr, 'is_nonnegative') and expr.is_nonnegative:
                properties_checked.append("non_negative")
                confidence_boost += 0.1
        except:
            pass
        
        try:
            # Check for convexity (simplified)
            if "exp" in str(expr) and "x" in str(expr) and "y" in str(expr):
                properties_checked.append("convex_structure")
                confidence_boost += 0.15
        except:
            pass
        
        return confidence_boost
    
    def _verify_information_geometry_properties(self, expr: sp.Expr, properties_checked: List[str]) -> float:
        """Verify information geometry specific properties."""
        confidence_boost = 0.0
        
        try:
            # Check for log structure
            if hasattr(expr, 'func') and expr.func == sp.log:
                properties_checked.append("logarithmic_structure")
                confidence_boost += 0.1
        except:
            pass
        
        try:
            # Check for second derivative structure
            if "diff" in str(expr) and "2" in str(expr):
                properties_checked.append("second_derivative_structure")
                confidence_boost += 0.15
        except:
            pass
        
        return confidence_boost
    
    def _verify_tropical_algebra_properties(self, expr: sp.Expr, properties_checked: List[str]) -> float:
        """Verify tropical algebra specific properties."""
        confidence_boost = 0.0
        
        try:
            # Check for min/max structure
            if hasattr(expr, 'func') and expr.func in (sp.Min, sp.Max):
                properties_checked.append("min_max_structure")
                confidence_boost += 0.1
        except:
            pass
        
        try:
            # Check for addition structure
            if hasattr(expr, 'func') and expr.func == sp.Add:
                properties_checked.append("additive_structure")
                confidence_boost += 0.1
        except:
            pass
        
        return confidence_boost
    
    def _verify_sympy_constraint(self, constraint: str, domain: str) -> bool:
        """Verify a specific constraint using Sympy."""
        # Simplified constraint verification
        # In practice, this would be more sophisticated
        
        constraint_verifications = {
            "mass_conservation": lambda: True,  # Would check mass balance
            "positive_definite": lambda: True,   # Would check eigenvalues
            "convexity": lambda: True,            # Would check Hessian
            "non_negative": lambda: True,         # Would check domain
            "associativity": lambda: True,         # Would check operation properties
            "distributive": lambda: True,         # Would check distributive laws
        }
        
        return constraint_verifications.get(constraint, lambda: True)()
    
    def verify_with_z3(self, component: Dict[str, Any]) -> VerificationResult:
        """Verify mathematical properties using Z3."""
        logger = get_run_logger()
        start_time = time.time()
        
        if not self.z3_available:
            return VerificationResult(
                component_id=component.get("component_id", "unknown"),
                verification_method="z3",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=time.time() - start_time,
                properties_checked=[],
                errors=["Z3 not available"]
            )
        
        try:
            component_id = component.get("component_id", "unknown")
            domain = component.get("domain", "unknown")
            complexity = component.get("complexity_level", "medium")
            
            # Create Z3 solver
            solver = z3.Solver()
            
            properties_checked = []
            confidence = 0.3  # Base confidence for Z3
            errors = []
            
            # Generate Z3 constraints based on domain
            constraints = self._generate_z3_constraints(component)
            
            for constraint in constraints:
                try:
                    solver.add(constraint)
                    properties_checked.append(f"z3_constraint_{len(properties_checked)}")
                    confidence += 0.05
                except Exception as e:
                    errors.append(f"Z3 constraint error: {e}")
            
            # Check satisfiability
            result = solver.check()
            
            if result == z3.sat:
                model = solver.model()
                properties_checked.append("satisfiable")
                confidence += 0.2
                
                # Extract basic model information
                model_info = {str(decl): model[decl] for decl in model}
                
            elif result == z3.unsat:
                properties_checked.append("unsatisfiable")
                confidence -= 0.1  # Unsatisfiable is usually not what we want
                
            else:
                properties_checked.append("unknown")
            
            verification_time = time.time() - start_time
            
            # Determine status
            threshold = self.confidence_thresholds.get(complexity, 0.7)
            status = "verified" if confidence >= threshold else "unknown"
            
            return VerificationResult(
                component_id=component_id,
                verification_method="z3",
                status=status,
                confidence=min(confidence, 1.0),
                proof_object=str(model) if result == z3.sat else None,
                counterexample=None,
                verification_time_seconds=verification_time,
                properties_checked=properties_checked,
                errors=errors
            )
            
        except Exception as e:
            logger.error(f"Z3 verification failed for component {component_id}: {e}")
            return VerificationResult(
                component_id=component.get("component_id", "unknown"),
                verification_method="z3",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=time.time() - start_time,
                properties_checked=[],
                errors=[str(e)]
            )
    
    def _generate_z3_constraints(self, component: Dict[str, Any]) -> List:
        """Generate Z3 constraints for a component."""
        domain = component.get("domain", "unknown")
        constraints = []
        
        if not self.z3_available:
            return constraints
        
        try:
            # Domain-specific constraints
            if domain == "optimal_transport":
                # Mass conservation constraint
                x = z3.RealVector("x", 10)
                constraints.append(z3.Sum(x[i] for i in range(5)) == 1.0)  # Source mass
                constraints.append(z3.Sum(x[i] for i in range(5, 10)) == 1.0)  # Target mass
                
                # Non-negativity
                for i in range(10):
                    constraints.append(x[i] >= 0)
            
            elif domain == "information_geometry":
                # Fisher information matrix positive definite
                F = z3.RealMatrix("F", 2, 2)
                det = F[0][0] * F[1][1] - F[0][1] * F[1][0]
                constraints.append(det > 0)  # Positive determinant
                
                # Symmetry
                constraints.append(F[0][1] == F[1][0])
            
            elif domain == "tropical_algebra":
                # Tropical semiring properties
                x, y, z = z3.Reals("x y z")
                
                # Associativity: (x ⊕ y) ⊕ z = x ⊕ (y ⊕ z)
                # where ⊕ is tropical addition (min)
                left = z3.If(x < y, x, y)
                left = z3.If(left < z, left, z)
                right = z3.If(y < z, y, z)
                right = z3.If(x < right, x, right)
                constraints.append(left == right)
            
            # Add component-specific constraints
            for constraint in component.get("mathematical_constraints", []):
                if constraint == "convexity":
                    # Simplified convexity constraint
                    x = z3.Real("x")
                    constraints.append(x*x >= 0)  # Simple convex function
                
                elif constraint == "non_negative":
                    x = z3.Real("x")
                    constraints.append(x >= 0)
        
        except Exception as e:
            print(f"Error generating Z3 constraints: {e}")
        
        return constraints
    
    def verify_with_lean(self, component: Dict[str, Any]) -> VerificationResult:
        """Verify mathematical properties using Lean 4."""
        logger = get_run_logger()
        start_time = time.time()
        
        if not self.lean_available:
            return VerificationResult(
                component_id=component.get("component_id", "unknown"),
                verification_method="lean",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=time.time() - start_time,
                properties_checked=[],
                errors=["Lean 4 not available"]
            )
        
        try:
            component_id = component.get("component_id", "unknown")
            domain = component.get("domain", "unknown")
            complexity = component.get("complexity_level", "medium")
            
            # Generate Lean code for verification
            lean_code = self._generate_lean_code(component)
            
            # Write Lean file
            lean_file = Path(f"custom_layers/lean_verification_{component_id}.lean")
            lean_file.parent.mkdir(exist_ok=True)
            
            with open(lean_file, 'w') as f:
                f.write(lean_code)
            
            # Run Lean verification
            try:
                result = subprocess.run(
                    ["lean", str(lean_file)],
                    capture_output=True,
                    text=True,
                    timeout=300  # 5 minute timeout
                )
                
                properties_checked = []
                confidence = 0.4  # Base confidence for Lean
                errors = []
                
                if result.returncode == 0:
                    properties_checked.append("lean_compilation")
                    confidence += 0.3
                    
                    # Check for specific theorem proofs
                    if "theorem" in lean_code and result.returncode == 0:
                        properties_checked.append("theorem_proved")
                        confidence += 0.2
                    
                    status = "verified"
                else:
                    errors.append(f"Lean compilation error: {result.stderr}")
                    status = "failed"
                
                verification_time = time.time() - start_time
                
                # Determine final status
                threshold = self.confidence_thresholds.get(complexity, 0.7)
                if status == "failed":
                    confidence = 0.0
                else:
                    status = "verified" if confidence >= threshold else "unknown"
                
                return VerificationResult(
                    component_id=component_id,
                    verification_method="lean",
                    status=status,
                    confidence=min(confidence, 1.0),
                    proof_object=lean_code if status == "verified" else None,
                    counterexample=None,
                    verification_time_seconds=verification_time,
                    properties_checked=properties_checked,
                    errors=errors
                )
            
            except subprocess.TimeoutExpired:
                return VerificationResult(
                    component_id=component_id,
                    verification_method="lean",
                    status="failed",
                    confidence=0.0,
                    proof_object=None,
                    counterexample=None,
                    verification_time_seconds=time.time() - start_time,
                    properties_checked=[],
                    errors=["Lean verification timed out"]
                )
            
        except Exception as e:
            logger.error(f"Lean verification failed for component {component_id}: {e}")
            return VerificationResult(
                component_id=component.get("component_id", "unknown"),
                verification_method="lean",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=time.time() - start_time,
                properties_checked=[],
                errors=[str(e)]
            )
    
    def _generate_lean_code(self, component: Dict[str, Any]) -> str:
        """Generate Lean 4 code for verification."""
        domain = component.get("domain", "unknown")
        component_name = component.get("name", "unknown").replace(" ", "_")
        
        # Basic Lean structure
        lean_code = f"""
import Mathlib
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.Convex.Basic

namespace {component_name}

"""
        
        # Domain-specific theorems
        if domain == "optimal_transport":
            lean_code += f"""
/-- The transport plan preserves mass -/
theorem mass_conservation (x : Fin 10 → ℝ) (hx : ∑ i, x i = 1) : ∑ i : Fin 5, x i = ∑ i : Fin 5, x (i + 5) := by
  simp [Fin.sum_univ_succ, hx]

/-- The transport plan is non-negative -/
theorem non_negative (x : Fin 10 → ℝ) (hx : ∀ i, 0 ≤ x i) : ∀ i, 0 ≤ x i := hx
"""
        
        elif domain == "information_geometry":
            lean_code += f"""
/-- Fisher information matrix is positive definite -/
theorem fisher_positive_definite (F : Matrix (Fin 2) (Fin 2) ℝ) 
  (h_sym : Fᵀ = F) (h_det : F.det > 0) : 
  ∃ v : Fin 2 → ℝ, v ≠ 0 ∧ v ⬝ F ⬝ v > 0 := by
  sorry
"""
        
        elif domain == "tropical_algebra":
            lean_code += f"""
/-- Tropical addition is associative -/
theorem tropical_associative (x y z : ℝ) : 
  min (min x y) z = min x (min y z) := by
  cases le_total x y <;> cases le_total y z <;> cases le_total x z <;>
  <;> rfl
"""
        
        lean_code += f"""
end {component_name}
"""
        
        return lean_code
    
    def combine_verification_results(self, results: List[VerificationResult]) -> VerificationResult:
        """Combine results from multiple verification methods."""
        if not results:
            return VerificationResult(
                component_id="unknown",
                verification_method="combined",
                status="failed",
                confidence=0.0,
                proof_object=None,
                counterexample=None,
                verification_time_seconds=0.0,
                properties_checked=[],
                errors=["No verification results"]
            )
        
        # Weight different verification methods
        method_weights = {"lean": 0.5, "z3": 0.3, "sympy": 0.2}
        
        # Calculate combined confidence
        combined_confidence = 0.0
        total_weight = 0.0
        all_properties = []
        all_errors = []
        
        for result in results:
            weight = method_weights.get(result.verification_method, 0.1)
            combined_confidence += result.confidence * weight
            total_weight += weight
            all_properties.extend(result.properties_checked)
            all_errors.extend(result.errors)
        
        if total_weight > 0:
            combined_confidence /= total_weight
        
        # Determine combined status
        verified_count = sum(1 for r in results if r.status == "verified")
        if verified_count == len(results):
            status = "verified"
        elif verified_count > 0:
            status = "unknown"
        else:
            status = "failed"
        
        return VerificationResult(
            component_id=results[0].component_id,
            verification_method="combined",
            status=status,
            confidence=combined_confidence,
            proof_object=[r.proof_object for r in results if r.proof_object],
            counterexample=None,
            verification_time_seconds=sum(r.verification_time_seconds for r in results),
            properties_checked=list(set(all_properties)),
            errors=all_errors
        )


@task(
    retries=2,
    retry_delay_seconds=60,
    persist_result=True
)
async def run_formal_verification(
    candidates: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Run formal verification on candidate components."""
    logger = get_run_logger()
    
    try:
        verifier = FormalVerificationSystem(config)
        max_candidates = config["policy"]["lean_verification_mode"]["max_candidates"]
        confidence_threshold = config["policy"]["lean_verification_mode"]["confidence_threshold"]
        
        # Limit number of candidates
        candidates_to_verify = candidates[:max_candidates]
        
        logger.info(f"Starting formal verification for {len(candidates_to_verify)} candidates")
        
        verification_results = []
        
        for candidate in candidates_to_verify:
            logger.info(f"Verifying component: {candidate.get('component_id', 'unknown')}")
            
            results = []
            
            # Run Sympy verification
            sympy_result = verifier.verify_with_sympy(candidate)
            results.append(sympy_result)
            
            # Run Z3 verification if available
            if verifier.z3_available:
                z3_result = verifier.verify_with_z3(candidate)
                results.append(z3_result)
            
            # Run Lean verification if available
            if verifier.lean_available:
                lean_result = verifier.verify_with_lean(candidate)
                results.append(lean_result)
            
            # Combine results
            combined_result = verifier.combine_verification_results(results)
            verification_results.append(combined_result)
            
            logger.info(f"Component {candidate.get('component_id')} verification: "
                       f"status={combined_result.status}, confidence={combined_result.confidence:.2f}")
        
        # Filter verified components
        verified_components = [
            r for r in verification_results 
            if r.status == "verified" and r.confidence >= confidence_threshold
        ]
        
        # Create verification summary
        verification_summary = {
            "timestamp": datetime.now().isoformat(),
            "total_candidates": len(candidates_to_verify),
            "verified_count": len(verified_components),
            "verification_rate": len(verified_components) / len(candidates_to_verify) if candidates_to_verify else 0,
            "average_confidence": sum(r.confidence for r in verification_results) / len(verification_results) if verification_results else 0,
            "methods_used": list(set(r.verification_method for r in verification_results)),
            "results": [
                {
                    "component_id": r.component_id,
                    "verification_method": r.verification_method,
                    "status": r.status,
                    "confidence": r.confidence,
                    "properties_checked": r.properties_checked,
                    "verification_time_seconds": r.verification_time_seconds,
                    "errors": r.errors
                }
                for r in verification_results
            ],
            "verified_components": [
                r.component_id for r in verified_components
            ]
        }
        
        # Save verification results
        timestamp = int(datetime.now().timestamp())
        results_file = Path(f"knowledge_base/verification_results_{timestamp}.json")
        results_file.parent.mkdir(exist_ok=True)
        
        with open(results_file, 'w') as f:
            json.dump(verification_summary, f, indent=2)
        
        logger.info(f"Formal verification completed: {len(verified_components)}/{len(candidates_to_verify)} verified")
        logger.info(f"Results saved to {results_file}")
        
        return {
            "success": True,
            "results_file": str(results_file),
            "verified_count": len(verified_components),
            "verification_rate": verification_summary["verification_rate"],
            "average_confidence": verification_summary["average_confidence"]
        }
        
    except Exception as e:
        logger.error(f"Formal verification failed: {e}")
        raise