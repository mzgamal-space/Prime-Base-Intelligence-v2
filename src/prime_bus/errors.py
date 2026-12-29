"""
errors.py — PrimeAnalogyBus Exception Hierarchy
===============================================
"""

from __future__ import annotations


class PrimeBusError(Exception):
    """Base exception for all prime_bus transport, validation, and firewall errors."""


class BusAirGapViolationError(PrimeBusError, PermissionError):
    """Raised whenever a route violates the hard OpenCI -> OpenDI/OpenGI air-gap firewall."""


class BusStratificationError(PrimeBusError, ValueError):
    """Raised when an OpenDI -> OpenGI snapshot read violates epoch <= t-1 or L2-L3 immutability."""


class BusValidationError(PrimeBusError, ValueError):
    """Raised on malformed PrimeAnalogyPacket invariants (O/J/K/M/P) or Theorem 7B contamination."""


class BusRouteNotFoundError(PrimeBusError, KeyError):
    """Raised when a valid destination endpoint has no registered handler."""
