"""
knowledge_oracle.py — Verified KB & Peer-Review Oracle for Stopping & Missing Info
==================================================================================
Connects OpenGI and OpenDI to verified knowledge bases / peer-reviewed evidence so
both models know:
  1. When to stop refinement (`STOP_CORROBORATED`: CAKI plateau + N_term contraction + verified corroboration)
  2. When required premises or empirical facts are missing (`HALT_MISSING_INFO` -> `MissingInfoSignal`)
  3. When finite Power budgets are exhausted (`HALT_BUDGET_EXHAUSTED`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Literal, Optional, Protocol, Sequence, Tuple

from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF, evaluate_caki

EvidenceSourceType = Literal["PEER_REVIEW", "VERIFIED_KB", "L0_L3_ANCHOR", "EMPIRICAL_ASSAY"]
StoppingAction = Literal["CONTINUE", "STOP_CORROBORATED", "HALT_MISSING_INFO", "HALT_BUDGET_EXHAUSTED"]


@dataclass(frozen=True)
class PeerReviewEvidenceRecord:
    record_id: str
    source_type: EvidenceSourceType
    domain_id: str
    predicates_supported: FrozenSet[str]
    confidence: float = 0.95
    citation_uri: str = ""
    verified: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(f"confidence must lie in [0, 1]; got {self.confidence}")
        norm = frozenset(str(p).strip().lower() for p in self.predicates_supported if str(p).strip())
        object.__setattr__(self, "predicates_supported", norm)


@dataclass(frozen=True)
class MissingInfoSignal:
    domain_id: str
    missing_predicates: Tuple[str, ...]
    missing_operators: Tuple[str, ...]
    recommended_sources: Tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class StoppingVerdict:
    action: StoppingAction
    caki: float
    delta_caki: float
    n_term: int
    corroborated_coverage: float
    missing_info: Optional[MissingInfoSignal]
    matched_evidence_ids: Tuple[str, ...]
    rationale: str


class VerifiedKnowledgeOracle(Protocol):
    def query_evidence(
        self,
        domain_id: str,
        required_predicates: Sequence[str],
    ) -> Tuple[PeerReviewEvidenceRecord, ...]:
        ...


class InMemoryVerifiedKnowledgeOracle:
    """
    Deterministic verified knowledge-base / peer-review oracle registry for testing,
    local L0-L3 verification, and offline peer-review corpus grounding.
    """

    def __init__(self, records: Iterable[PeerReviewEvidenceRecord] = ()) -> None:
        self._records: Dict[str, PeerReviewEvidenceRecord] = {}
        for rec in records:
            self.register(rec)

    def register(self, record: PeerReviewEvidenceRecord) -> None:
        self._records[record.record_id] = record

    def query_evidence(
        self,
        domain_id: str,
        required_predicates: Sequence[str],
    ) -> Tuple[PeerReviewEvidenceRecord, ...]:
        req = {str(p).strip().lower() for p in required_predicates if str(p).strip()}
        matched: List[PeerReviewEvidenceRecord] = []
        for rec in self._records.values():
            if not rec.verified:
                continue
            if rec.domain_id != "*" and rec.domain_id != domain_id:
                continue
            if not req or (rec.predicates_supported & req):
                matched.append(rec)
        matched.sort(key=lambda r: (-r.confidence, r.record_id))
        return tuple(matched)


class EnoughThinkingOracleController:
    """
    Jointly governs OpenGI deduction and OpenDI synthesis stopping using:
      - CAKI convergence & P3 N_term contraction, AND
      - VerifiedKnowledgeOracle corroboration / missing-information detection.
    """

    def __init__(
        self,
        oracle: Optional[VerifiedKnowledgeOracle] = None,
        eps_caki: float = 1e-3,
        min_caki: float = 0.60,
        target_n_term: int = 4,
        min_corroboration: float = 1.0,
        min_confidence: float = 0.70,
        max_steps: int = 32,
        gamma_dom: float = DEFAULT_GAMMA_DOM,
        n_eff: float = DEFAULT_N_EFF,
    ) -> None:
        self.oracle = oracle or InMemoryVerifiedKnowledgeOracle()
        self.eps_caki = float(eps_caki)
        self.min_caki = float(min_caki)
        self.target_n_term = int(target_n_term)
        self.min_corroboration = float(min_corroboration)
        self.min_confidence = float(min_confidence)
        self.max_steps = int(max_steps)
        self.gamma_dom = float(gamma_dom)
        self.n_eff = float(n_eff)
        self._prev_caki: float = 0.0

    def reset(self) -> None:
        self._prev_caki = 0.0

    def evaluate_step(
        self,
        step_idx: int,
        domain_id: str,
        required_predicates: Sequence[str],
        I_nc: float,
        I_scale: float = 100.0,
        s_drift: float = 0.02,
        missing_operators: Sequence[str] = (),
        recommended_sources: Sequence[str] = ("PEER_REVIEW", "VERIFIED_KB", "L0_L3_ANCHOR"),
    ) -> StoppingVerdict:
        st = evaluate_caki(
            I_nc=I_nc,
            I_scale=I_scale,
            k_D=0.42,
            rho_nc=0.95,
            sigma=0.03,
            s_drift=s_drift,
            gamma_dom=self.gamma_dom,
            n_eff=self.n_eff,
        )
        delta = abs(st.caki - self._prev_caki)
        self._prev_caki = st.caki

        req_norm = tuple(dict.fromkeys(str(p).strip().lower() for p in required_predicates if str(p).strip()))
        evidence = self.oracle.query_evidence(domain_id=domain_id, required_predicates=req_norm)
        qualified = [r for r in evidence if r.verified and r.confidence >= self.min_confidence]
        supported: set[str] = set()
        for rec in qualified:
            supported.update(rec.predicates_supported)

        if req_norm:
            covered = [p for p in req_norm if p in supported]
            missing_preds = tuple(p for p in req_norm if p not in supported)
            coverage = len(covered) / float(len(req_norm))
        else:
            missing_preds = ()
            coverage = 1.0 if qualified else 0.0

        matched_ids = tuple(r.record_id for r in qualified)

        if missing_preds or coverage < self.min_corroboration or missing_operators:
            sig = MissingInfoSignal(
                domain_id=domain_id,
                missing_predicates=missing_preds,
                missing_operators=tuple(missing_operators),
                recommended_sources=tuple(recommended_sources),
                reason=(
                    f"Verified KB/peer-review corroboration incomplete ({coverage:.2%}); "
                    f"missing predicates={list(missing_preds)}, missing_ops={list(missing_operators)}."
                ),
            )
            return StoppingVerdict(
                action="HALT_MISSING_INFO",
                caki=st.caki,
                delta_caki=delta,
                n_term=st.n_term,
                corroborated_coverage=coverage,
                missing_info=sig,
                matched_evidence_ids=matched_ids,
                rationale=sig.reason,
            )

        if (
            step_idx >= 2
            and st.caki >= self.min_caki
            and delta < self.eps_caki
            and st.n_term <= self.target_n_term
        ):
            return StoppingVerdict(
                action="STOP_CORROBORATED",
                caki=st.caki,
                delta_caki=delta,
                n_term=st.n_term,
                corroborated_coverage=coverage,
                missing_info=None,
                matched_evidence_ids=matched_ids,
                rationale=(
                    f"Stopping: CAKI plateaued ({st.caki:.4f}, delta={delta:.6f}), "
                    f"N_term={st.n_term}, and verified KB/peer-review corroborated {coverage:.0%}."
                ),
            )

        if step_idx >= self.max_steps:
            return StoppingVerdict(
                action="HALT_BUDGET_EXHAUSTED",
                caki=st.caki,
                delta_caki=delta,
                n_term=st.n_term,
                corroborated_coverage=coverage,
                missing_info=None,
                matched_evidence_ids=matched_ids,
                rationale=f"Power budget limit reached at step {step_idx} (max_steps={self.max_steps}).",
            )

        return StoppingVerdict(
            action="CONTINUE",
            caki=st.caki,
            delta_caki=delta,
            n_term=st.n_term,
            corroborated_coverage=coverage,
            missing_info=None,
            matched_evidence_ids=matched_ids,
            rationale="Verified evidence present; continuing contractive refinement until CAKI plateau.",
        )
