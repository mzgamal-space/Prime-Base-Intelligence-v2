"""
transport.py — Pluggable PrimeBusTransport Backends (InProcess, MultiprocessIPC, HTTPJSON)
===========================================================================================
All three transport backends enforce the exact same PrimeBusACLValidator so Air-Gap
and Stratification guarantees hold identically in single-process, multi-process, and HTTP modes.
"""

from __future__ import annotations

import http.server
import multiprocessing
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, List, Protocol, Tuple

from prime_bus.acl import PrimeBusACLValidator
from prime_bus.errors import BusRouteNotFoundError, PrimeBusError
from prime_bus.schemas import (
    BusAuditRecord,
    BusEndpoint,
    BusEnvelope,
    deserialize_envelope,
    serialize_envelope,
)


class PrimeBusTransport(Protocol):
    def send(self, envelope: BusEnvelope) -> Any: ...
    def subscribe(self, endpoint: BusEndpoint, handler: Callable[[BusEnvelope], Any]) -> None: ...
    def audit_log(self) -> Tuple[BusAuditRecord, ...]: ...
    def close(self) -> None: ...


class InProcessBus:
    """Zero-copy synchronous in-process bus enforcing PrimeBusACLValidator."""

    def __init__(self, validator: PrimeBusACLValidator | None = None) -> None:
        self._validator = validator or PrimeBusACLValidator()
        self._handlers: Dict[BusEndpoint, Callable[[BusEnvelope], Any]] = {}
        self._audit: List[BusAuditRecord] = []
        self._lock = threading.RLock()
        self._seq = 0

    def subscribe(self, endpoint: BusEndpoint, handler: Callable[[BusEnvelope], Any]) -> None:
        with self._lock:
            self._handlers[endpoint] = handler

    def send(self, envelope: BusEnvelope) -> Any:
        t0 = time.perf_counter()
        try:
            self._validator.validate(envelope)
        except Exception as exc:
            with self._lock:
                self._seq += 1
                self._audit.append(
                    BusAuditRecord(
                        seq_id=self._seq,
                        source=envelope.source,
                        target=envelope.target,
                        kind=envelope.kind,
                        allowed=False,
                        worker_pid=os.getpid(),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        detail=str(exc),
                    )
                )
            raise

        with self._lock:
            handler = self._handlers.get(envelope.target)
        if handler is None:
            raise BusRouteNotFoundError(f"No handler subscribed for endpoint '{envelope.target.value}'.")

        res = handler(envelope)
        with self._lock:
            self._seq += 1
            self._audit.append(
                BusAuditRecord(
                    seq_id=self._seq,
                    source=envelope.source,
                    target=envelope.target,
                    kind=envelope.kind,
                    allowed=True,
                    worker_pid=os.getpid(),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    detail="OK",
                )
            )
        return res

    def audit_log(self) -> Tuple[BusAuditRecord, ...]:
        with self._lock:
            return tuple(self._audit)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Multiprocess spawn worker state & top-level pickle-safe dispatchers
# ---------------------------------------------------------------------------
_IPC_WORKER_HANDLER: Callable[[BusEnvelope], Any] | None = None


def _init_ipc_worker(handler: Callable[[BusEnvelope], Any] | None) -> None:
    global _IPC_WORKER_HANDLER
    _IPC_WORKER_HANDLER = handler


def _execute_ipc_worker(raw_envelope_bytes: bytes) -> Tuple[int, bytes, str]:
    """Executed inside spawned OS worker process."""
    env = deserialize_envelope(raw_envelope_bytes)
    PrimeBusACLValidator.validate(env)
    if _IPC_WORKER_HANDLER is None:
        raise BusRouteNotFoundError(f"Worker has no handler for endpoint '{env.target.value}'.")
    out = _IPC_WORKER_HANDLER(env)
    # Wrap raw result into canonical envelope or JSON-serializable marker for pickle-free IPC safety
    if isinstance(out, BusEnvelope):
        return os.getpid(), serialize_envelope(out), "ENVELOPE"
    resp_env = BusEnvelope(
        source=env.target,
        target=env.source,
        kind=env.kind,
        payload=out,
        current_synthesis_epoch=env.current_synthesis_epoch,
    )
    return os.getpid(), serialize_envelope(resp_env), "PAYLOAD"


class MultiprocessIPCBus:
    """
    Separate-OS-process bus using multiprocessing 'spawn' pools per subscribed endpoint.
    Handlers registered with subscribe() must be pickle-safe (top-level functions or picklable objects).
    """

    def __init__(self, validator: PrimeBusACLValidator | None = None) -> None:
        self._validator = validator or PrimeBusACLValidator()
        self._pools: Dict[BusEndpoint, ProcessPoolExecutor] = {}
        self._audit: List[BusAuditRecord] = []
        self._lock = threading.RLock()
        self._seq = 0
        self._mp_ctx = multiprocessing.get_context("spawn")

    def subscribe(self, endpoint: BusEndpoint, handler: Callable[[BusEnvelope], Any]) -> None:
        with self._lock:
            old = self._pools.pop(endpoint, None)
            if old is not None:
                old.shutdown(wait=False)
            self._pools[endpoint] = ProcessPoolExecutor(
                max_workers=1,
                mp_context=self._mp_ctx,
                initializer=_init_ipc_worker,
                initargs=(handler,),
            )

    def send(self, envelope: BusEnvelope) -> Any:
        t0 = time.perf_counter()
        try:
            self._validator.validate(envelope)
        except Exception as exc:
            with self._lock:
                self._seq += 1
                self._audit.append(
                    BusAuditRecord(
                        seq_id=self._seq,
                        source=envelope.source,
                        target=envelope.target,
                        kind=envelope.kind,
                        allowed=False,
                        worker_pid=os.getpid(),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        detail=str(exc),
                    )
                )
            raise

        with self._lock:
            pool = self._pools.get(envelope.target)
        if pool is None:
            raise BusRouteNotFoundError(f"No IPC worker subscribed for endpoint '{envelope.target.value}'.")

        raw_req = serialize_envelope(envelope)
        worker_pid, raw_resp, mode = pool.submit(_execute_ipc_worker, raw_req).result()
        resp_env = deserialize_envelope(raw_resp)
        result = resp_env if mode == "ENVELOPE" else resp_env.payload

        with self._lock:
            self._seq += 1
            self._audit.append(
                BusAuditRecord(
                    seq_id=self._seq,
                    source=envelope.source,
                    target=envelope.target,
                    kind=envelope.kind,
                    allowed=True,
                    worker_pid=int(worker_pid),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    detail="IPC_OK",
                )
            )
        return result

    def audit_log(self) -> Tuple[BusAuditRecord, ...]:
        with self._lock:
            return tuple(self._audit)

    def close(self) -> None:
        with self._lock:
            pools = list(self._pools.values())
            self._pools.clear()
        for pool in pools:
            pool.shutdown(wait=True)

    def __enter__(self) -> "MultiprocessIPCBus":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class HTTPJSONBus:
    """
    Lightweight stdlib HTTP/JSON transport enforcing PrimeBusACLValidator on both client send
    and HTTP server receive paths. Compatible with remote cloud GI/DI/DC + edge CI splits.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        validator: PrimeBusACLValidator | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self._validator = validator or PrimeBusACLValidator()
        self._handlers: Dict[BusEndpoint, Callable[[BusEnvelope], Any]] = {}
        self._audit: List[BusAuditRecord] = []
        self._lock = threading.RLock()
        self._seq = 0
        self.timeout_s = float(timeout_s)

        bus_ref = self

        class _BusHTTPHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.path != "/prime-bus/dispatch":
                    self.send_error(404, "Not Found")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                try:
                    env = deserialize_envelope(raw_body)
                    bus_ref._validator.validate(env)
                except PrimeBusError as exc:
                    err_bytes = str(exc).encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("X-PrimeBus-Error", type(exc).__name__)
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

                with bus_ref._lock:
                    handler = bus_ref._handlers.get(env.target)
                if handler is None:
                    self.send_error(404, f"Endpoint {env.target.value} not subscribed")
                    return

                out = handler(env)
                if isinstance(out, BusEnvelope):
                    mode = "ENVELOPE"
                    resp_env = out
                else:
                    mode = "PAYLOAD"
                    resp_env = BusEnvelope(
                        source=env.target,
                        target=env.source,
                        kind=env.kind,
                        payload=out,
                        current_synthesis_epoch=env.current_synthesis_epoch,
                    )
                resp_bytes = serialize_envelope(resp_env)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-PrimeBus-Mode", mode)
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
                return None

        self._server = http.server.ThreadingHTTPServer((host, port), _BusHTTPHandler)
        self.host, self.port = self._server.server_address
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def subscribe(self, endpoint: BusEndpoint, handler: Callable[[BusEnvelope], Any]) -> None:
        with self._lock:
            self._handlers[endpoint] = handler

    def send(self, envelope: BusEnvelope) -> Any:
        t0 = time.perf_counter()
        try:
            self._validator.validate(envelope)
        except Exception as exc:
            with self._lock:
                self._seq += 1
                self._audit.append(
                    BusAuditRecord(
                        seq_id=self._seq,
                        source=envelope.source,
                        target=envelope.target,
                        kind=envelope.kind,
                        allowed=False,
                        worker_pid=os.getpid(),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        detail=str(exc),
                    )
                )
            raise

        raw_req = serialize_envelope(envelope)
        req = urllib.request.Request(
            url=f"{self.base_url}/prime-bus/dispatch",
            data=raw_req,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            mode = resp.headers.get("X-PrimeBus-Mode", "PAYLOAD")
            raw_resp = resp.read()
        resp_env = deserialize_envelope(raw_resp)
        result = resp_env if mode == "ENVELOPE" else resp_env.payload

        with self._lock:
            self._seq += 1
            self._audit.append(
                BusAuditRecord(
                    seq_id=self._seq,
                    source=envelope.source,
                    target=envelope.target,
                    kind=envelope.kind,
                    allowed=True,
                    worker_pid=os.getpid(),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    detail="HTTP_OK",
                )
            )
        return result

    def audit_log(self) -> Tuple[BusAuditRecord, ...]:
        with self._lock:
            return tuple(self._audit)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> "HTTPJSONBus":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
