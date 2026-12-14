"""Potential-based reward shaping (PBRS) utilities.

For a potential ``Phi(s)`` and discount ``gamma``, the shaping term

    F(s, s') = gamma * Phi(s') - Phi(s)

leaves the optimal policy unchanged (Ng et al., 1999).  PFCC uses the negative
predicted queue as ``Phi``.
"""
from __future__ import annotations

from typing import Optional


def potential_shaping(phi: float, phi_next: float, gamma: float) -> float:
    return float(gamma) * float(phi_next) - float(phi)


class PBRSState:
    """Stateful helper that handles the first step after reset."""

    def __init__(self, gamma: float = 0.999):
        self.gamma = float(gamma)
        self.prev: Optional[float] = None

    def reset(self, phi: Optional[float] = None) -> None:
        self.prev = None if phi is None else float(phi)

    def shaping(self, phi_next: float) -> float:
        phi_next = float(phi_next)
        if self.prev is None:
            self.prev = phi_next
            return 0.0
        f = potential_shaping(self.prev, phi_next, self.gamma)
        self.prev = phi_next
        return f
