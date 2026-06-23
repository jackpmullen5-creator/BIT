"""The BIT <-> core boundary state machine.

Funding (DDA -> BIT) and defunding (BIT -> DDA) each require two writes in two
systems — the bank core and the BIT subledger — that cannot share one atomic
transaction. A crash, or an uncertain core call, can leave a crossing half
done. This module owns the ordering, the durable intent record (``crossings``),
and the recovery that drives any half-finished crossing to a correct terminal
state.

Ordering rule: never let money be spendable before it is real.

  Funding (DDA -> BIT): core leg FIRST, then the subledger mirror.
    If we crash between, cash sits in the omnibus with no owner — an orphan
    credit. recover() finds the crossing, asks the core "did ref X post?", and
    on POSTED completes the mirror. The client never sees money it can't spend.

  Defunding (BIT -> DDA): subledger HOLD first (so the funds can't be double
    spent), then the core leg, then settle the hold into a real debit.
    If we crash after the core posts, the hold is still open — recover() asks
    the core, sees POSTED, and settles. The client never accesses money that
    already left.

The uncertain case is never guessed. An UNCERTAIN core result parks the
crossing in NEEDS_CORE_QUERY; recover() resolves it by querying the core.

Every crossing carries an idempotency key. The core post, the subledger mirror,
the hold, and the settle all derive their own keys from it, so retries and
recovery post nothing new.

This shares the ledger's SQLite connection (so crossing records live in the
same database as the subledger) and uses the ledger's public, self-locking
methods for all money movement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import threading
from typing import List, Optional

from .ledger import Ledger, OMNIBUS_ID
from .mock_core import CoreResult, MockCore, OMNIBUS as CORE_OMNIBUS, PostStatus


class Kind(str, Enum):
    FUNDING = "funding"
    DEFUNDING = "defunding"


class State(str, Enum):
    STARTED = "started"            # crossing recorded, core leg not yet done
    HELD = "held"                  # defunding: subledger hold placed
    NEEDS_CORE_QUERY = "needs_core_query"  # uncertain core call; recover() resolves
    SETTLED = "settled"            # terminal: fully applied
    REJECTED = "rejected"          # terminal: cleanly not applied


TERMINAL = (State.SETTLED, State.REJECTED)


class BoundaryCrash(Exception):
    """Injected only in tests, to simulate the process dying mid-crossing."""


@dataclass(frozen=True)
class Crossing:
    key: str
    kind: Kind
    client: str
    dda: str
    amount: int
    core_ref: str
    state: State
    created_at: str
    updated_at: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS crossings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    key         TEXT NOT NULL UNIQUE,
    kind        TEXT NOT NULL CHECK (kind IN ('funding', 'defunding')),
    client      TEXT NOT NULL,
    dda         TEXT NOT NULL,
    amount      INTEGER NOT NULL CHECK (amount > 0),
    core_ref    TEXT NOT NULL,
    state       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Boundary:
    def __init__(self, ledger: Ledger, core: MockCore) -> None:
        self._ledger = ledger
        self._core = core
        self._conn = ledger._conn  # shared connection; same database, durable
        self._lock = threading.Lock()
        with self._conn:
            self._conn.executescript(_SCHEMA)

        # Test-only crash injection points. None in normal operation.
        self.crash_after_core_post = False
        self.crash_after_hold = False

    # ----------------------------------------------------------------- #
    # Derived keys (everything traces back to the crossing key)
    # ----------------------------------------------------------------- #
    @staticmethod
    def _core_ref(key: str) -> str:
        return f"xing:{key}"

    @staticmethod
    def _mirror_key(key: str) -> str:
        return f"mirror:{key}"

    @staticmethod
    def _hold_ref(key: str) -> str:
        return f"hold:{key}"

    @staticmethod
    def _settle_key(key: str) -> str:
        return f"settle:{key}"

    # ----------------------------------------------------------------- #
    # Funding: DDA -> BIT  (core leg first, then subledger mirror)
    # ----------------------------------------------------------------- #
    def fund(
        self, client: str, amount: int, key: str, dda: Optional[str] = None
    ) -> Crossing:
        dda = dda or client
        with self._lock:
            existing = self._get(key)
            if existing is not None:
                return existing
            self._insert(key, Kind.FUNDING, client, dda, amount)

            # Core leg first: pull cash from the client's DDA into the omnibus.
            result = self._core.post(
                self._core_ref(key), debit=dda, credit=CORE_OMNIBUS, amount=amount
            )
            self._maybe_crash("crash_after_core_post")

            if result is CoreResult.SUCCESS:
                # Cash is real in the omnibus; now mirror ownership to the client.
                self._ledger.transfer(
                    OMNIBUS_ID, client, amount, self._mirror_key(key)
                )
                return self._set_state(key, State.SETTLED)
            if result is CoreResult.REJECT:
                return self._set_state(key, State.REJECTED)
            # UNCERTAIN: do not guess. Park and let recover() ask the core.
            return self._set_state(key, State.NEEDS_CORE_QUERY)

    # ----------------------------------------------------------------- #
    # Defunding: BIT -> DDA  (hold first, then core leg, then settle)
    # ----------------------------------------------------------------- #
    def defund(
        self, client: str, amount: int, key: str, dda: Optional[str] = None
    ) -> Crossing:
        dda = dda or client
        with self._lock:
            existing = self._get(key)
            if existing is not None:
                return existing
            self._insert(key, Kind.DEFUNDING, client, dda, amount)

            # Hold first: reserve the client's funds so they cannot be spent
            # again while the cash is leaving.
            self._ledger.place_hold(client, amount, self._hold_ref(key))
            self._set_state(key, State.HELD)
            self._maybe_crash("crash_after_hold")

            # Core leg: push cash from the omnibus out to the client's DDA.
            result = self._core.post(
                self._core_ref(key), debit=CORE_OMNIBUS, credit=dda, amount=amount
            )
            self._maybe_crash("crash_after_core_post")

            if result is CoreResult.SUCCESS:
                self._ledger.settle_hold(
                    self._hold_ref(key), OMNIBUS_ID, self._settle_key(key)
                )
                return self._set_state(key, State.SETTLED)
            if result is CoreResult.REJECT:
                self._ledger.release_hold(self._hold_ref(key))
                return self._set_state(key, State.REJECTED)
            # UNCERTAIN: leave the hold open, park, and let recover() resolve it.
            return self._set_state(key, State.NEEDS_CORE_QUERY)

    # ----------------------------------------------------------------- #
    # Recovery: drive every non-terminal crossing to a correct terminal state
    # ----------------------------------------------------------------- #
    def recover(self) -> List[Crossing]:
        """Resolve every in-flight crossing by asking the core the truth. Safe
        to run repeatedly and on every startup. Returns the crossings it
        touched, in their resulting state."""
        with self._lock:
            touched: List[Crossing] = []
            for c in self._all_non_terminal():
                if c.kind is Kind.FUNDING:
                    touched.append(self._recover_funding(c))
                else:
                    touched.append(self._recover_defunding(c))
            return touched

    def _recover_funding(self, c: Crossing) -> Crossing:
        status = self._core.query(self._core_ref(c.key))
        if status is PostStatus.POSTED:
            # Cash is in the omnibus. Complete the mirror (idempotent).
            self._ledger.transfer(
                OMNIBUS_ID, c.client, c.amount, self._mirror_key(c.key)
            )
            return self._set_state(c.key, State.SETTLED)
        # Not posted: the client was never credited, so retrying the core leg
        # is safe. The ref is fixed, so this cannot double-post.
        result = self._core.post(
            self._core_ref(c.key), debit=c.dda, credit=CORE_OMNIBUS, amount=c.amount
        )
        if result is CoreResult.SUCCESS:
            self._ledger.transfer(
                OMNIBUS_ID, c.client, c.amount, self._mirror_key(c.key)
            )
            return self._set_state(c.key, State.SETTLED)
        if result is CoreResult.REJECT:
            return self._set_state(c.key, State.REJECTED)
        return self._set_state(c.key, State.NEEDS_CORE_QUERY)

    def _recover_defunding(self, c: Crossing) -> Crossing:
        # If we crashed before placing the hold, place it now (idempotent).
        if self._ledger.hold(self._hold_ref(c.key)) is None:
            self._ledger.place_hold(c.client, c.amount, self._hold_ref(c.key))

        status = self._core.query(self._core_ref(c.key))
        if status is PostStatus.POSTED:
            # Cash already left the omnibus; settle the hold into a real debit.
            self._ledger.settle_hold(
                self._hold_ref(c.key), OMNIBUS_ID, self._settle_key(c.key)
            )
            return self._set_state(c.key, State.SETTLED)
        # Not posted: the hold protected the funds, so retrying the core leg is
        # safe.
        result = self._core.post(
            self._core_ref(c.key), debit=CORE_OMNIBUS, credit=c.dda, amount=c.amount
        )
        if result is CoreResult.SUCCESS:
            self._ledger.settle_hold(
                self._hold_ref(c.key), OMNIBUS_ID, self._settle_key(c.key)
            )
            return self._set_state(c.key, State.SETTLED)
        if result is CoreResult.REJECT:
            self._ledger.release_hold(self._hold_ref(c.key))
            return self._set_state(c.key, State.REJECTED)
        return self._set_state(c.key, State.NEEDS_CORE_QUERY)

    # ----------------------------------------------------------------- #
    # Crossing record persistence
    # ----------------------------------------------------------------- #
    def crossing(self, key: str) -> Optional[Crossing]:
        with self._lock:
            return self._get(key)

    def _maybe_crash(self, point: str) -> None:
        if getattr(self, point):
            setattr(self, point, False)
            raise BoundaryCrash(point)

    def _insert(
        self, key: str, kind: Kind, client: str, dda: str, amount: int
    ) -> None:
        now = _now()
        with self._conn:
            self._conn.execute(
                "INSERT INTO crossings (key, kind, client, dda, amount, "
                "core_ref, state, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    kind.value,
                    client,
                    dda,
                    amount,
                    self._core_ref(key),
                    State.STARTED.value,
                    now,
                    now,
                ),
            )

    def _set_state(self, key: str, state: State) -> Crossing:
        with self._conn:
            self._conn.execute(
                "UPDATE crossings SET state = ?, updated_at = ? WHERE key = ?",
                (state.value, _now(), key),
            )
        return self._get(key)

    def _get(self, key: str) -> Optional[Crossing]:
        row = self._conn.execute(
            "SELECT * FROM crossings WHERE key = ?", (key,)
        ).fetchone()
        return self._row(row) if row is not None else None

    def _all_non_terminal(self) -> List[Crossing]:
        rows = self._conn.execute(
            "SELECT * FROM crossings WHERE state NOT IN (?, ?) ORDER BY id",
            (State.SETTLED.value, State.REJECTED.value),
        ).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(row) -> Crossing:
        return Crossing(
            key=row["key"],
            kind=Kind(row["kind"]),
            client=row["client"],
            dda=row["dda"],
            amount=row["amount"],
            core_ref=row["core_ref"],
            state=State(row["state"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
