"""
signoff.py — Sole Human Ê Sign-Off SSOT & Pluggable Approval Providers (OpenDC)
===============================================================================
Holds exclusive Single-Source-Of-Truth authority for Human Ê Sign-Off in PBI v2.0.0:
  - Prototype default (`human_signoff_required = False`): explicitly bypasses human blocking
    for automated prototype testing while logging `signoff_bypassed_prototype_mode=True`
    and `approver_identity="PROTOTYPE_BYPASS"` (`is_phenomenal_human_authority=False`).
  - Strict production mode (`human_signoff_required = True`): fail-closed — NEVER auto-approves
    without an explicit HumanSignOffProvider returning an approved HumanSignOffCertificate
    whose `signed_payload_digest == req.payload_digest_sha256`, `is_phenomenal_human_authority=True`,
    and `signoff_bypassed_prototype_mode=False`.
"""

from __future__ import annotations

import datetime
import json
import queue
import threading
import urllib.error
import urllib.request
import uuid
from typing import Callable, Dict, List, Optional, Protocol, Set, Tuple

from prime_bus.schemas import HumanSignOffCertificate, HumanSignOffRequest


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class HumanSignOffProvider(Protocol):
    def request_approval(self, req: HumanSignOffRequest) -> HumanSignOffCertificate:
        ...


class ExplicitTestSignOffProvider:
    """
    Deterministic test fixture for Human Ê Sign-Off.
    Fail-closed by default (`approve_all=False`) unless explicitly enabled or req_id is whitelisted.
    """

    def __init__(
        self,
        approved_req_ids: Optional[Set[str]] = None,
        approve_all: bool = False,
        approver_identity: str = "human_reviewer_01",
        notes: str = "",
    ) -> None:
        self.approved_req_ids = set(approved_req_ids or ())
        self.approve_all = bool(approve_all)
        self.approver_identity = str(approver_identity)
        self.notes = str(notes)
        self.received_requests: List[HumanSignOffRequest] = []

    def request_approval(self, req: HumanSignOffRequest) -> HumanSignOffCertificate:
        self.received_requests.append(req)
        ok = self.approve_all or (req.signoff_req_id in self.approved_req_ids)
        return HumanSignOffCertificate(
            cert_id=f"cert_{uuid.uuid4().hex[:12]}",
            signoff_req_id=req.signoff_req_id,
            approved=bool(ok),
            approver_identity=self.approver_identity if ok else f"{self.approver_identity}:DENIED",
            signed_payload_digest=req.payload_digest_sha256,
            issued_at_utc=_utc_iso(),
            is_phenomenal_human_authority=True,
            signoff_bypassed_prototype_mode=False,
            notes=self.notes or ("Approved by explicit test sign-off provider." if ok else "Denied by explicit test provider."),
        )


class InteractiveCLIProvider:
    """Synchronous CLI prompt provider for terminal human Ê authorization."""

    def __init__(
        self,
        approver_identity: str = "cli_operator",
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.approver_identity = str(approver_identity)
        self.input_fn = input_fn

    def request_approval(self, req: HumanSignOffRequest) -> HumanSignOffCertificate:
        prompt = (
            f"[OpenDC Human Ê Sign-Off Required] req={req.signoff_req_id} "
            f"kind={req.reason_kind} requester={req.requester.value}\n"
            f"Summary: {req.summary}\nDigest: {req.payload_digest_sha256}\nApprove? [y/N]: "
        )
        try:
            ans = str(self.input_fn(prompt)).strip().lower()
        except Exception:
            ans = ""
        ok = ans in ("y", "yes", "approve", "approved")
        return HumanSignOffCertificate(
            cert_id=f"cert_{uuid.uuid4().hex[:12]}",
            signoff_req_id=req.signoff_req_id,
            approved=ok,
            approver_identity=self.approver_identity,
            signed_payload_digest=req.payload_digest_sha256,
            issued_at_utc=_utc_iso(),
            is_phenomenal_human_authority=True,
            signoff_bypassed_prototype_mode=False,
            notes="CLI human decision",
        )


class AsyncQueueProvider:
    """
    Thread-safe asynchronous approval queue for web dashboards or background reviewers.
    Fail-closed on timeout (approved=False).
    """

    def __init__(self, timeout_s: float = 30.0) -> None:
        self.timeout_s = float(timeout_s)
        self._lock = threading.RLock()
        self._pending: Dict[str, HumanSignOffRequest] = {}
        self._events: Dict[str, threading.Event] = {}
        self._results: Dict[str, HumanSignOffCertificate] = {}

    def list_pending(self) -> Tuple[HumanSignOffRequest, ...]:
        with self._lock:
            return tuple(self._pending.values())

    def submit_decision(
        self,
        signoff_req_id: str,
        approved: bool,
        approver_identity: str,
        notes: str = "",
    ) -> HumanSignOffCertificate:
        with self._lock:
            if signoff_req_id not in self._pending:
                raise KeyError(f"Unknown pending signoff_req_id '{signoff_req_id}'.")
            req = self._pending[signoff_req_id]
            cert = HumanSignOffCertificate(
                cert_id=f"cert_{uuid.uuid4().hex[:12]}",
                signoff_req_id=signoff_req_id,
                approved=bool(approved),
                approver_identity=str(approver_identity),
                signed_payload_digest=req.payload_digest_sha256,
                issued_at_utc=_utc_iso(),
                is_phenomenal_human_authority=True,
                signoff_bypassed_prototype_mode=False,
                notes=notes,
            )
            self._results[signoff_req_id] = cert
            self._events[signoff_req_id].set()
            return cert

    def request_approval(self, req: HumanSignOffRequest) -> HumanSignOffCertificate:
        ev = threading.Event()
        with self._lock:
            self._pending[req.signoff_req_id] = req
            self._events[req.signoff_req_id] = ev
        signaled = ev.wait(timeout=self.timeout_s)
        with self._lock:
            self._pending.pop(req.signoff_req_id, None)
            self._events.pop(req.signoff_req_id, None)
            cert = self._results.pop(req.signoff_req_id, None)
        if signaled and cert is not None:
            return cert
        return HumanSignOffCertificate(
            cert_id=f"cert_{uuid.uuid4().hex[:12]}",
            signoff_req_id=req.signoff_req_id,
            approved=False,
            approver_identity="QUEUE_TIMEOUT_FAIL_CLOSED",
            signed_payload_digest=req.payload_digest_sha256,
            issued_at_utc=_utc_iso(),
            is_phenomenal_human_authority=True,
            signoff_bypassed_prototype_mode=False,
            notes=f"Timed out after {self.timeout_s:.1f}s (fail-closed).",
        )


class WebhookApprovalProvider:
    """
    HTTP JSON webhook approval provider using stdlib urllib (fail-closed on network/parse failure).
    """

    def __init__(self, webhook_url: str, timeout_s: float = 10.0) -> None:
        self.webhook_url = str(webhook_url)
        self.timeout_s = float(timeout_s)

    def request_approval(self, req: HumanSignOffRequest) -> HumanSignOffCertificate:
        body = json.dumps(
            {
                "signoff_req_id": req.signoff_req_id,
                "requester": req.requester.value,
                "reason_kind": req.reason_kind,
                "summary": req.summary,
                "payload_digest_sha256": req.payload_digest_sha256,
                "l4_caki": req.l4_caki,
                "l3_ref_caki": req.l3_ref_caki,
                "reg_residuals": list(req.reg_residuals),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        http_req = urllib.request.Request(
            url=self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return HumanSignOffCertificate(
                cert_id=str(data.get("cert_id") or f"cert_{uuid.uuid4().hex[:12]}"),
                signoff_req_id=str(data.get("signoff_req_id") or req.signoff_req_id),
                approved=bool(data.get("approved", False)),
                approver_identity=str(data.get("approver_identity") or ""),
                signed_payload_digest=str(data.get("signed_payload_digest") or req.payload_digest_sha256),
                issued_at_utc=str(data.get("issued_at_utc") or _utc_iso()),
                is_phenomenal_human_authority=bool(data.get("is_phenomenal_human_authority", False)),
                signoff_bypassed_prototype_mode=bool(data.get("signoff_bypassed_prototype_mode", False)),
                notes=str(data.get("notes", "")),
            )
        except Exception as exc:
            return HumanSignOffCertificate(
                cert_id=f"cert_{uuid.uuid4().hex[:12]}",
                signoff_req_id=req.signoff_req_id,
                approved=False,
                approver_identity="WEBHOOK_ERROR_FAIL_CLOSED",
                signed_payload_digest=req.payload_digest_sha256,
                issued_at_utc=_utc_iso(),
                is_phenomenal_human_authority=True,
                signoff_bypassed_prototype_mode=False,
                notes=f"Webhook approval failed (fail-closed): {exc}",
            )


class HumanSignOffAuthority:
    """
    Sole OpenDC Human Ê Sign-Off Authority (SSOT).
    Prototype default (`human_signoff_required=False`) bypasses human blocking cleanly while
    recording audit metadata; strict production (`human_signoff_required=True`) is fail-closed.
    """

    def __init__(
        self,
        human_signoff_required: bool = False,
        provider: Optional[HumanSignOffProvider] = None,
    ) -> None:
        self.human_signoff_required = bool(human_signoff_required)
        self.provider = provider
        self._lock = threading.RLock()
        self._certs: Dict[str, HumanSignOffCertificate] = {}
        self._audit_log: List[HumanSignOffCertificate] = []

    def request_signoff(
        self,
        req: HumanSignOffRequest,
        human_signoff_required: Optional[bool] = None,
    ) -> HumanSignOffCertificate:
        eff_required = (
            self.human_signoff_required
            if human_signoff_required is None
            else bool(human_signoff_required)
        )
        if not eff_required:
            cert = HumanSignOffCertificate(
                cert_id=f"cert_proto_{uuid.uuid4().hex[:12]}",
                signoff_req_id=req.signoff_req_id,
                approved=True,
                approver_identity="PROTOTYPE_BYPASS",
                signed_payload_digest=req.payload_digest_sha256,
                issued_at_utc=_utc_iso(),
                is_phenomenal_human_authority=False,
                signoff_bypassed_prototype_mode=True,
                notes="v2.0.0 prototype mode: human_signoff_required=False (audited bypass).",
            )
            with self._lock:
                self._certs[cert.cert_id] = cert
                self._audit_log.append(cert)
            return cert

        if self.provider is None:
            cert = HumanSignOffCertificate(
                cert_id=f"cert_denied_{uuid.uuid4().hex[:12]}",
                signoff_req_id=req.signoff_req_id,
                approved=False,
                approver_identity="NO_PROVIDER_FAIL_CLOSED",
                signed_payload_digest=req.payload_digest_sha256,
                issued_at_utc=_utc_iso(),
                is_phenomenal_human_authority=True,
                signoff_bypassed_prototype_mode=False,
                notes="Strict sign-off required but no HumanSignOffProvider configured (fail-closed).",
            )
            with self._lock:
                self._certs[cert.cert_id] = cert
                self._audit_log.append(cert)
            return cert

        raw_cert = self.provider.request_approval(req)
        violations: List[str] = []
        if raw_cert.signoff_req_id != req.signoff_req_id:
            violations.append("signoff_req_id mismatch")
        if raw_cert.signed_payload_digest != req.payload_digest_sha256:
            violations.append("signed_payload_digest mismatch")
        if not raw_cert.is_phenomenal_human_authority:
            violations.append("is_phenomenal_human_authority must be True under strict sign-off")
        if raw_cert.approver_identity.strip() in ("", "PROTOTYPE_BYPASS"):
            violations.append("invalid approver_identity")
        if raw_cert.signoff_bypassed_prototype_mode:
            violations.append("signoff_bypassed_prototype_mode cannot be True under strict sign-off")

        if raw_cert.approved and violations:
            cert = HumanSignOffCertificate(
                cert_id=f"cert_invalid_{uuid.uuid4().hex[:12]}",
                signoff_req_id=req.signoff_req_id,
                approved=False,
                approver_identity="INVALID_CERT_FAIL_CLOSED",
                signed_payload_digest=req.payload_digest_sha256,
                issued_at_utc=_utc_iso(),
                is_phenomenal_human_authority=False,
                signoff_bypassed_prototype_mode=False,
                notes="Rejected invalid provider certificate: " + "; ".join(violations),
            )
        else:
            cert = raw_cert

        with self._lock:
            self._certs[cert.cert_id] = cert
            self._audit_log.append(cert)
        return cert

    def verify_certificate(
        self,
        cert_id: str,
        expected_digest: str,
        require_human_authority: Optional[bool] = None,
    ) -> bool:
        with self._lock:
            cert = self._certs.get(cert_id)
        if cert is None or not cert.approved:
            return False
        if cert.signed_payload_digest != expected_digest:
            return False
        need_human = (
            self.human_signoff_required
            if require_human_authority is None
            else bool(require_human_authority)
        )
        if need_human:
            return bool(
                cert.is_phenomenal_human_authority
                and not cert.signoff_bypassed_prototype_mode
                and cert.approver_identity.strip() not in ("", "PROTOTYPE_BYPASS")
            )
        return True

    def audit_history(self) -> Tuple[HumanSignOffCertificate, ...]:
        with self._lock:
            return tuple(self._audit_log)
