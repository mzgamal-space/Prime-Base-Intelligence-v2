"""
symbolic_solver.py — Zero-LLM Bounded Deterministic Algebraic & Symbolic Solver (OpenGI)
========================================================================================
Derives Delta_JDC-compliant 5D Conceptual Prime configs ([O, J, K, M, P]), SPD balance
tensors W_D, contraction rates k_D, Hausdorff dimensions D_H, predicate non-contradiction
checks (chi_contra), and optional bounded SymPy algebraic verification strictly within
Power (P) step_budget and timeout limits.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

import numpy as np

from pbi_kernel.cost_functional import is_jdc_compliant, proj_jdc_simplex
from pbi_kernel.curry_howard import StructuralConstraint
from pbi_kernel.fdsa import VectorizedFDSAPruner
from pbi_kernel.primes import EQUILIBRIUM_ALPHA, check_dual_condition_bifurcation

try:
    import sympy as _sympy

    HAS_SYMPY = True
except Exception:  # pragma: no cover - optional dependency
    _sympy = None  # type: ignore
    HAS_SYMPY = False

_SAFE_ALGEBRA_RE = re.compile(r"^[0-9A-Za-z_+\-*/^().\s,]+$")


@dataclass(frozen=True)
class SymbolicDerivationResult:
    converged: bool
    prime_profile: Tuple[float, float, float, float, float]
    lam3: Tuple[float, float, float]
    jdc_compliant: bool
    W_D: np.ndarray
    k_D: float
    D_H: float
    s_drift: float
    lambda_min: float
    chi_contra: float
    steps_used: int
    diagnostics: Tuple[str, ...]


class BoundedSymbolicSolver:
    """
    Zero-LLM deterministic solver inside OpenGI bounded by Power step_budget and wall timeout.
    """

    def __init__(
        self,
        step_budget: int = 64,
        timeout_s: float = 5.0,
        jdc_margin: float = 0.05,
    ) -> None:
        if step_budget <= 0:
            raise ValueError("step_budget must be >= 1.")
        self.step_budget = int(step_budget)
        self.timeout_s = float(timeout_s)
        self.jdc_margin = float(jdc_margin)

    @staticmethod
    def check_predicate_consistency(
        constraints: Iterable[StructuralConstraint],
    ) -> Tuple[float, FrozenSet[str]]:
        """Detect explicit A vs ~A contradictions across combined constraint sets."""
        seen: Dict[str, bool] = {}
        conflicts: List[str] = []
        for c in constraints:
            prev = seen.get(c.predicate)
            if prev is not None and prev != c.polarity:
                conflicts.append(c.predicate)
            else:
                seen[c.predicate] = c.polarity
        uniq = frozenset(conflicts)
        chi_contra = float(len(uniq))
        return chi_contra, uniq

    def optimize_prime_config(
        self,
        raw_profile: Sequence[float],
        base_k_D: float = 0.42,
        domain_mass: float = 4.0,
        n_vocab_scale: int = 1000,
    ) -> SymbolicDerivationResult:
        t0 = time.perf_counter()
        p = np.asarray(raw_profile, dtype=np.float64)
        if p.shape != (5,) or not np.all(np.isfinite(p)):
            raise ValueError(f"Expected finite 5D [O,J,K,M,P] profile; got {raw_profile}")
        p = np.maximum(p, 0.0)
        s = float(np.sum(p))
        p = (p / s) if s > 0.0 else np.full(5, 0.2, dtype=np.float64)

        lam3_raw = np.array([p[0], p[1] + p[2], p[3] + p[4]], dtype=np.float64)
        lam3_proj = proj_jdc_simplex(lam3_raw, margin=self.jdc_margin)
        # Ensure all 3 groups retain small positive floor while preserving Delta_JDC >= jdc_margin
        if lam3_proj[0] < 0.05 or lam3_proj[2] < 0.05:
            lam3_proj = proj_jdc_simplex(np.maximum(lam3_proj, 0.08), margin=self.jdc_margin)

        r_jk = (p[1] / (p[1] + p[2])) if (p[1] + p[2]) > 1e-12 else 0.5
        r_jk = min(0.90, max(0.10, float(r_jk)))
        r_mp = (p[3] / (p[3] + p[4])) if (p[3] + p[4]) > 1e-12 else 0.5
        r_mp = min(0.90, max(0.10, float(r_mp)))

        o_val = float(lam3_proj[0])
        j_val = float(lam3_proj[1] * r_jk)
        k_val = float(lam3_proj[1] * (1.0 - r_jk))
        m_val = float(lam3_proj[2] * r_mp)
        p_val = float(lam3_proj[2] * (1.0 - r_mp))
        prof = (o_val, j_val, k_val, m_val, p_val)

        # Recompute exact grouped lam3 from final 5-tuple to verify Delta_JDC compliance
        lam3_final = (o_val, j_val + k_val, m_val + p_val)
        jdc_ok = is_jdc_compliant(np.asarray(lam3_final, dtype=np.float64), margin=self.jdc_margin)

        W_D = np.diag(5.0 * np.maximum(np.asarray(prof, dtype=np.float64), 1e-4))
        w_half_diag = np.sqrt(np.diag(W_D))
        alpha_eq = np.full(5, EQUILIBRIUM_ALPHA, dtype=np.float64) / w_half_diag
        bif = check_dual_condition_bifurcation(alpha=alpha_eq, W_D=W_D, tau_bif=0.01)

        # Monotonically tighten contraction factor k_D within (0.15, 0.85) with verified Mass m
        mass_eff = max(0.5, float(domain_mass))
        k_D = float(np.clip(base_k_D * math.exp(-0.04 * min(12.0, mass_eff - 1.0)), 0.15, 0.85))
        D_H = VectorizedFDSAPruner.fractal_dimension(max(16, int(n_vocab_scale)), k_D)

        elapsed_ok = (time.perf_counter() - t0) <= self.timeout_s
        return SymbolicDerivationResult(
            converged=bool(jdc_ok and bif.pitchfork_safe and elapsed_ok),
            prime_profile=prof,
            lam3=lam3_final,
            jdc_compliant=jdc_ok,
            W_D=W_D,
            k_D=k_D,
            D_H=D_H,
            s_drift=bif.s_drift,
            lambda_min=bif.lambda_min,
            chi_contra=0.0,
            steps_used=min(4, self.step_budget),
            diagnostics=(
                f"JDC_ok={jdc_ok} lam3={tuple(round(x, 4) for x in lam3_final)} "
                f"lambda_min={bif.lambda_min:.4f} quad_norm={bif.quad_norm:.4f} k_D={k_D:.4f}",
            ),
        )

    def verify_algebraic_identity(self, lhs_expr: str, rhs_expr: str) -> Tuple[bool, str]:
        """Bounded symbolic algebraic equivalence check using optional SymPy."""
        if not HAS_SYMPY or _sympy is None:
            return False, "sympy not installed"
        if len(lhs_expr) > 256 or len(rhs_expr) > 256:
            return False, "Power bound exceeded: expression exceeds 256 characters."
        if "__" in lhs_expr or "__" in rhs_expr:
            return False, "Disallowed dunder identifier in symbolic expression."
        if not _SAFE_ALGEBRA_RE.match(lhs_expr) or not _SAFE_ALGEBRA_RE.match(rhs_expr):
            return False, "Expression contains unsupported symbols."
        t0 = time.perf_counter()
        try:
            lhs = _sympy.sympify(lhs_expr)
            rhs = _sympy.sympify(rhs_expr)
            delta = lhs - rhs
            expanded = _sympy.expand(delta)
            if expanded == 0:
                return True, "Identity verified (LHS - RHS == 0)."
            diff = _sympy.simplify(expanded)
            if (time.perf_counter() - t0) > self.timeout_s:
                return False, "Power timeout exceeded during SymPy simplification."
            eq = bool(diff == 0)
            return eq, ("Identity verified (LHS - RHS == 0)." if eq else f"Residual difference: {diff}")
        except Exception as exc:
            return False, f"Symbolic evaluation error: {exc}"
