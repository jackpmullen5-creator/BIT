"""A stand-in for Burling's real bank core.

This is a *contract definition*, not throwaway code. It models the two things
the boundary needs from the core and — critically — the three ways a core call
can end, because the hard part of BIT is surviving the third one.

Modelled here:
  * Client DDA accounts and the BIT omnibus account, each with a cash balance.
  * ``post(ref, debit, credit, amount)`` — move cash between two core accounts.
    A post is idempotent on ``ref``: the same ref applied twice moves money once.
  * ``query(ref)`` — ask the core whether a given ref actually posted. This is
    what recovery relies on: the boundary never guesses, it asks.

The three outcomes of a post:
  * ``SUCCESS``  — the post applied; the caller knows it.
  * ``REJECT``   — the post did not apply; the caller knows it (clean failure).
  * ``UNCERTAIN``— the call died without an answer. The post may or may not have
                   applied at the core; the caller cannot tell. Only ``query``
                   reveals the truth.

To make failure modes testable, faults are injected explicitly via
``fail_next(...)``. An UNCERTAIN fault also says whether the post *actually*
applied at the core, so tests can construct both "uncertain but it did post"
and "uncertain and it did not" — the two cases recovery must tell apart.

Replace this with the real core adapter in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

OMNIBUS = "omnibus"


class CoreResult(Enum):
    SUCCESS = "success"
    REJECT = "reject"
    UNCERTAIN = "uncertain"


class PostStatus(Enum):
    POSTED = "posted"
    NOT_POSTED = "not_posted"


class CoreError(Exception):
    """Misuse of the core (unknown account, etc.)."""


@dataclass
class _Fault:
    result: CoreResult
    applied: bool  # for UNCERTAIN: did the post actually land at the core?


class MockCore:
    def __init__(self) -> None:
        self._balances: Dict[str, int] = {OMNIBUS: 0}
        self._posted_refs: Dict[str, bool] = {}  # ref -> applied?
        self._next_fault: Optional[_Fault] = None

    # ----------------------------------------------------------------- #
    # Setup / inspection
    # ----------------------------------------------------------------- #
    def open_dda(self, account_id: str, opening_balance: int = 0) -> None:
        if account_id in self._balances:
            raise CoreError(f"account already exists: {account_id!r}")
        self._balances[account_id] = opening_balance

    def omnibus_balance(self) -> int:
        return self._balances[OMNIBUS]

    def balance(self, account_id: str) -> int:
        if account_id not in self._balances:
            raise CoreError(f"unknown account: {account_id!r}")
        return self._balances[account_id]

    # ----------------------------------------------------------------- #
    # Fault injection (test seam)
    # ----------------------------------------------------------------- #
    def fail_next(self, result: CoreResult, applied: bool = False) -> None:
        """Make the next post return ``result``. For UNCERTAIN, ``applied``
        controls whether the post nonetheless lands at the core."""
        self._next_fault = _Fault(result=result, applied=applied)

    # ----------------------------------------------------------------- #
    # The core operations the boundary uses
    # ----------------------------------------------------------------- #
    def post(self, ref: str, debit: str, credit: str, amount: int) -> CoreResult:
        """Move ``amount`` from ``debit`` to ``credit``. Idempotent on ``ref``."""
        if amount <= 0:
            raise CoreError("amount must be positive")
        if debit not in self._balances:
            raise CoreError(f"unknown account: {debit!r}")
        if credit not in self._balances:
            raise CoreError(f"unknown account: {credit!r}")

        # Idempotency: a ref already applied never moves money twice.
        if self._posted_refs.get(ref):
            return CoreResult.SUCCESS

        fault = self._next_fault
        self._next_fault = None

        if fault is not None and fault.result is CoreResult.REJECT:
            return CoreResult.REJECT

        # Natural reject: the debited account cannot go negative (the omnibus
        # may, as the pooled position, but a client DDA cannot overdraw here).
        if debit != OMNIBUS and self._balances[debit] < amount:
            return CoreResult.REJECT

        if fault is not None and fault.result is CoreResult.UNCERTAIN:
            if fault.applied:
                self._apply(ref, debit, credit, amount)
            return CoreResult.UNCERTAIN

        self._apply(ref, debit, credit, amount)
        return CoreResult.SUCCESS

    def query(self, ref: str) -> PostStatus:
        """The source of truth recovery asks: did this ref post?"""
        return (
            PostStatus.POSTED
            if self._posted_refs.get(ref)
            else PostStatus.NOT_POSTED
        )

    def _apply(self, ref: str, debit: str, credit: str, amount: int) -> None:
        self._balances[debit] -= amount
        self._balances[credit] += amount
        self._posted_refs[ref] = True
