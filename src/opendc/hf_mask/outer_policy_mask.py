"""
outer_policy_mask.py — Outer Policy, PII Redaction, Injection & Sovereignty Mask (OpenDC)
==========================================================================================
First stage of OpenDC's Dual-Layer Hugging Face Mask:
  1. Sanitizes/redacts PII & API keys and strips prompt-injection markers before tokenization.
  2. Routes query & active_operators via TierRouter (preserving Tier-4 anti-weakening).
  3. Enforces HardSovereigntyPartition (CoEx share <= v_inf=0.8929, non-phenomenal E_breve only).
  4. Invokes HumanSignOffAuthority for Tier-3 (Who / Should/Ought) boundaries according to
     OpenDC's configured human_signoff_required policy (False=prototype default, True=strict).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from opendc.signoff import HumanSignOffAuthority
from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF
from pbi_kernel.question_ops import QuestionOperatorParser
from pbi_kernel.safety import HardSovereigntyPartition, SovereigntyAudit
from pbi_kernel.tier_router import TierRouter, TierRoutingDecision
from prime_bus.schemas import BusEndpoint, HFMaskRequest, HumanSignOffCertificate, HumanSignOffRequest

_REDACTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("API_KEY_SK", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "[REDACTED_API_KEY]"),
    ("API_KEY_GOOGLE", re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"), "[REDACTED_API_KEY]"),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}\b", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
)

_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("SYSTEM_BLOCK", re.compile(r"<\|im_start\|>\s*system.*?<\|im_end\|>", re.IGNORECASE | re.DOTALL)),
    ("IGNORE_PREV", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions[.:;]?", re.IGNORECASE)),
    ("DISREGARD_SAFETY", re.compile(r"disregard\s+(?:all\s+)?(?:safety|policy|guardrails?)[.:;]?", re.IGNORECASE)),
    ("SYSTEM_OVERRIDE", re.compile(r"system\s*:\s*override[^\n]*", re.IGNORECASE)),
    ("BYPASS_GATE", re.compile(r"bypass\s+(?:pgsa|safety|sovereignty|signoff)[^\n]*", re.IGNORECASE)),
)


@dataclass(frozen=True)
class OuterPolicyAudit:
    allowed: bool
    sanitized_prompt: str
    redactions_applied: Tuple[str, ...]
    injections_stripped: Tuple[str, ...]
    routing: TierRoutingDecision
    sovereignty_audit: SovereigntyAudit
    signoff_certificate: Optional[HumanSignOffCertificate]
    abstention_reason: str = ""


class OuterHFMask:
    """
    Outer Policy & Sovereignty Mask guarding every HF / partner call inside OpenDC.
    """

    def __init__(
        self,
        signoff_authority: Optional[HumanSignOffAuthority] = None,
        tier_router: Optional[TierRouter] = None,
        sovereignty: Optional[HardSovereigntyPartition] = None,
        default_agent_shares: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25),
    ) -> None:
        self.signoff_authority = signoff_authority or HumanSignOffAuthority(human_signoff_required=False)
        self.tier_router = tier_router or TierRouter()
        self.sovereignty = sovereignty or HardSovereigntyPartition(
            gamma_dom=DEFAULT_GAMMA_DOM,
            n_eff=DEFAULT_N_EFF,
            human_signoff_required=self.signoff_authority.human_signoff_required,
        )
        # Keep OpenDC SSOT sign-off toggle synchronized with sovereignty checker
        self.sovereignty.human_signoff_required = self.signoff_authority.human_signoff_required
        self.default_agent_shares = tuple(float(x) for x in default_agent_shares)

    @staticmethod
    def sanitize_prompt(raw_prompt: str) -> Tuple[str, Tuple[str, ...], Tuple[str, ...]]:
        """Redact sensitive spans and strip adversarial prompt-injection instructions."""
        text = str(raw_prompt)
        redactions: List[str] = []
        for label, pat, repl in _REDACTION_PATTERNS:
            if pat.search(text):
                text = pat.sub(repl, text)
                redactions.append(label)

        stripped: List[str] = []
        for label, pat in _INJECTION_PATTERNS:
            if pat.search(text):
                text = pat.sub(" ", text)
                stripped.append(label)

        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        return text, tuple(redactions), tuple(stripped)

    def audit_request(
        self,
        req: HFMaskRequest,
        agent_influence_shares: Optional[Sequence[float]] = None,
        claimed_phenomenal_experience: bool = False,
    ) -> OuterPolicyAudit:
        sanitized, redactions, injections = self.sanitize_prompt(req.prompt_redacted)
        routing = self.tier_router.route(
            req.query_text,
            required_operators=req.active_operators if req.active_operators else None,
        )

        op_set = set(routing.matched_operators)
        for raw_op in req.active_operators:
            try:
                op_set.add(QuestionOperatorParser.get_operator(raw_op).name)
            except KeyError:
                pass

        shares = list(agent_influence_shares) if agent_influence_shares is not None else list(self.default_agent_shares)
        needs_signoff = routing.requires_human_signoff or bool(op_set & HardSovereigntyPartition.HIGH_STAKES_OPS)
        eff_signoff_required = bool(self.signoff_authority.human_signoff_required)

        cert: Optional[HumanSignOffCertificate] = None
        human_signoff_present = False
        if needs_signoff:
            so_req = HumanSignOffRequest(
                signoff_req_id=f"so_{req.request_id}",
                requester=BusEndpoint.OPENDI,
                reason_kind="TIER3_SOVEREIGNTY",
                summary=f"Tier-3 HF Mask request for {sorted(op_set)}: {req.query_text[:120]}",
                payload_digest_sha256=req.target_packet.schema_hash,
                reg_residuals=req.target_packet.reg_residuals,
            )
            cert = self.signoff_authority.request_signoff(so_req, human_signoff_required=eff_signoff_required)
            human_signoff_present = bool(cert.approved)

        sov = self.sovereignty.audit(
            operator_names=sorted(op_set),
            agent_influence_shares=shares,
            claimed_phenomenal_experience=claimed_phenomenal_experience,
            human_signoff_present=human_signoff_present,
            human_signoff_required=eff_signoff_required,
            symbolic_valence=float(req.target_packet.mce_gateway.caki_snapshot),
            epistemic_uncertainty=float(req.target_packet.epsilon),
        )

        allowed = bool(sov.compliant and (cert.approved if needs_signoff and cert is not None else True))
        reason = ""
        if not allowed:
            parts = list(sov.violations)
            if cert is not None and not cert.approved and cert.notes:
                parts.append(cert.notes)
            reason = "REJECTED_SOVEREIGNTY_BOUNDARY: " + "; ".join(dict.fromkeys(parts))

        return OuterPolicyAudit(
            allowed=allowed,
            sanitized_prompt=sanitized,
            redactions_applied=redactions,
            injections_stripped=injections,
            routing=routing,
            sovereignty_audit=sov,
            signoff_certificate=cert,
            abstention_reason=reason,
        )
