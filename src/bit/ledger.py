"""The BIT core double-entry ledger.

Design rules (do not violate):

  * The append-only ``entries`` log is the source of truth. Balances are
    DERIVED by summing it, never stored as mutable numbers. There is no
    "update a balance" path anywhere in this module.
  * Every transfer is double-entry and nets to zero: one debit entry and one
    credit entry of equal magnitude. Money cannot be created or destroyed by a
    transfer, only moved.
  * Client subaccounts partition the pooled cash. A single internal *omnibus*
    contra account is the other side of any value crossing the bank boundary
    (funding / defunding). Client<->client transfers never touch it, so they
    cannot change the client total — the aggregate the bank's core must match.
  * ``reconcile()`` enforces the one rule everything depends on:

        sum(client balances) == the core's reported omnibus cash

    and additionally checks the log's internal integrity (every entry nets to
    zero, so the sum over *all* accounts must be exactly zero). On any drift it
    FREEZES the ledger rather than let it silently diverge. A frozen ledger
    refuses all further writes until an operator explicitly clears it.

Storage is SQLite for zero-setup portability. Writes are serialized by an
app-level lock; the schema and discipline map directly to Postgres with
SERIALIZABLE isolation (see README "Production notes"), where the lock is
replaced by row locks and unique constraints.

Amounts are always integer minor units (e.g. cents). Floats are never used.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

# The canonical id and kind of the single internal contra account. Its ledger
# balance is the negative mirror of the total client position; reconcile()
# compares the (positive) client total against the core's omnibus cash.
OMNIBUS_ID = "omnibus"

KIND_CLIENT = "client"
KIND_OMNIBUS = "omnibus"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class LedgerError(Exception):
    """Base class for all ledger errors."""


class LedgerFrozen(LedgerError):
    """Raised on any write attempt against a frozen ledger."""


class AccountError(LedgerError):
    """Unknown account, or an account used in a way its kind forbids."""


class InsufficientFunds(LedgerError):
    """A client cannot move money it does not hold."""


class ValidationError(LedgerError):
    """Malformed transfer (non-positive / non-integer amount, etc.)."""


class ReconciliationError(LedgerError):
    """The invariant broke. The ledger has been frozen."""


# --------------------------------------------------------------------------- #
# Value objects
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Transfer:
    id: int
    idempotency_key: str
    amount: int
    src: str
    dst: str
    created_at: str


@dataclass(frozen=True)
class ReconcileResult:
    ok: bool
    client_total: int
    core_omnibus: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('client', 'omnibus')),
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transfers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    amount          INTEGER NOT NULL CHECK (amount > 0),
    src             TEXT NOT NULL REFERENCES accounts(id),
    dst             TEXT NOT NULL REFERENCES accounts(id),
    created_at      TEXT NOT NULL
);

-- The append-only log. NOTHING in this module updates or deletes from it.
CREATE TABLE IF NOT EXISTS entries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    transfer_id  INTEGER NOT NULL REFERENCES transfers(id),
    account_id   TEXT NOT NULL REFERENCES accounts(id),
    amount       INTEGER NOT NULL,          -- signed minor units
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entries_account ON entries(account_id);

-- Single-row freeze flag. This is operational metadata, not part of the log.
CREATE TABLE IF NOT EXISTS ledger_state (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    frozen     INTEGER NOT NULL DEFAULT 0,
    reason     TEXT,
    frozen_at  TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Ledger:
    """Append-only, double-entry book-transfer ledger.

    The public surface is deliberately small: open accounts, post balanced
    transfers, read derived balances, and reconcile against the core. There is
    no method that sets a balance directly.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        # check_same_thread=False because the app-level lock below — not SQLite's
        # own thread affinity — is what serializes our writes. In the Postgres
        # port this lock goes away in favor of SERIALIZABLE + row locks.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        with self._conn:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO ledger_state (id, frozen) VALUES (1, 0)"
            )
            # The omnibus contra account always exists.
            self._conn.execute(
                "INSERT OR IGNORE INTO accounts (id, kind, created_at) "
                "VALUES (?, ?, ?)",
                (OMNIBUS_ID, KIND_OMNIBUS, _now()),
            )

    # ----------------------------------------------------------------- #
    # Accounts
    # ----------------------------------------------------------------- #
    def open_account(self, account_id: str, kind: str = KIND_CLIENT) -> None:
        """Open a new account. Defaults to a client subaccount."""
        if kind not in (KIND_CLIENT, KIND_OMNIBUS):
            raise ValidationError(f"unknown account kind: {kind!r}")
        with self._lock:
            self._check_not_frozen()
            existing = self._conn.execute(
                "SELECT kind FROM accounts WHERE id = ?", (account_id,)
            ).fetchone()
            if existing is not None:
                raise AccountError(f"account already exists: {account_id!r}")
            with self._conn:
                self._conn.execute(
                    "INSERT INTO accounts (id, kind, created_at) VALUES (?, ?, ?)",
                    (account_id, kind, _now()),
                )

    def _account_kind(self, account_id: str) -> str:
        row = self._conn.execute(
            "SELECT kind FROM accounts WHERE id = ?", (account_id,)
        ).fetchone()
        if row is None:
            raise AccountError(f"unknown account: {account_id!r}")
        return row["kind"]

    # ----------------------------------------------------------------- #
    # Transfers (the only way the log grows)
    # ----------------------------------------------------------------- #
    def transfer(
        self, src: str, dst: str, amount: int, idempotency_key: str
    ) -> Transfer:
        """Post a balanced, double-entry transfer of ``amount`` from ``src`` to
        ``dst``.

        Writes exactly one ``transfers`` row and two ``entries`` (``-amount`` on
        ``src``, ``+amount`` on ``dst``) that sum to zero. A client source may
        not be overdrawn; the omnibus contra account may go negative (it is the
        counterweight to funded client cash).

        Idempotent on ``idempotency_key``: a retry with a key already seen posts
        nothing new and returns the original transfer.
        """
        if not isinstance(amount, int) or isinstance(amount, bool):
            raise ValidationError("amount must be an integer in minor units")
        if amount <= 0:
            raise ValidationError("amount must be positive")
        if src == dst:
            raise ValidationError("src and dst must differ")

        with self._lock:
            self._check_not_frozen()

            # Idempotency: a key we have already committed posts nothing new.
            prior = self._conn.execute(
                "SELECT * FROM transfers WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if prior is not None:
                if prior["src"] != src or prior["dst"] != dst or prior["amount"] != amount:
                    raise ValidationError(
                        "idempotency key reused with different transfer details"
                    )
                return self._row_to_transfer(prior)

            src_kind = self._account_kind(src)
            self._account_kind(dst)  # validate dst exists

            # A client cannot spend money it does not hold. The omnibus contra
            # account is exempt — it is allowed to run negative.
            if src_kind == KIND_CLIENT and self._balance(src) < amount:
                raise InsufficientFunds(
                    f"{src!r} balance {self._balance(src)} < transfer {amount}"
                )

            now = _now()
            with self._conn:
                cur = self._conn.execute(
                    "INSERT INTO transfers (idempotency_key, amount, src, dst, "
                    "created_at) VALUES (?, ?, ?, ?, ?)",
                    (idempotency_key, amount, src, dst, now),
                )
                transfer_id = cur.lastrowid
                self._conn.executemany(
                    "INSERT INTO entries (transfer_id, account_id, amount, "
                    "created_at) VALUES (?, ?, ?, ?)",
                    [
                        (transfer_id, src, -amount, now),
                        (transfer_id, dst, +amount, now),
                    ],
                )
            return Transfer(
                id=transfer_id,
                idempotency_key=idempotency_key,
                amount=amount,
                src=src,
                dst=dst,
                created_at=now,
            )

    # ----------------------------------------------------------------- #
    # Derived balances (never stored)
    # ----------------------------------------------------------------- #
    def _balance(self, account_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS bal FROM entries WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        return int(row["bal"])

    def balance(self, account_id: str) -> int:
        """Derived balance of one account, computed by summing its log entries."""
        with self._lock:
            self._account_kind(account_id)  # validate it exists
            return self._balance(account_id)

    def balances(self) -> Dict[str, int]:
        """Derived balance of every account."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT a.id AS id, COALESCE(SUM(e.amount), 0) AS bal "
                "FROM accounts a LEFT JOIN entries e ON e.account_id = a.id "
                "GROUP BY a.id"
            ).fetchall()
            return {r["id"]: int(r["bal"]) for r in rows}

    def _client_total(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(e.amount), 0) AS total "
            "FROM entries e JOIN accounts a ON a.id = e.account_id "
            "WHERE a.kind = ?",
            (KIND_CLIENT,),
        ).fetchone()
        return int(row["total"])

    def client_total(self) -> int:
        """Sum of all client subaccount balances — the figure that must equal
        the core's omnibus cash."""
        with self._lock:
            return self._client_total()

    # ----------------------------------------------------------------- #
    # Reconciliation & freeze
    # ----------------------------------------------------------------- #
    def reconcile(self, core_omnibus_balance: int) -> ReconcileResult:
        """Enforce the invariant against the core's reported omnibus cash.

        Two things must hold:
          1. Internal integrity: every transfer nets to zero, so the sum over
             ALL account balances must be exactly zero. A non-zero total means
             the log itself has been corrupted.
          2. The rule: sum(client balances) == core omnibus cash.

        On any violation the ledger is FROZEN and ``ReconciliationError`` is
        raised. On success a ``ReconcileResult`` is returned.
        """
        with self._lock:
            all_total = self._conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS t FROM entries"
            ).fetchone()["t"]
            if all_total != 0:
                reason = (
                    f"log integrity violated: entries net to {all_total}, not 0"
                )
                self._freeze(reason)
                raise ReconciliationError(reason)

            client_total = self._client_total()
            if client_total != core_omnibus_balance:
                reason = (
                    f"reconciliation drift: client total {client_total} != "
                    f"core omnibus {core_omnibus_balance}"
                )
                self._freeze(reason)
                raise ReconciliationError(reason)

            return ReconcileResult(
                ok=True,
                client_total=client_total,
                core_omnibus=core_omnibus_balance,
            )

    def is_frozen(self) -> bool:
        with self._lock:
            return self._frozen_reason() is not None

    def frozen_reason(self) -> Optional[str]:
        with self._lock:
            return self._frozen_reason()

    def _frozen_reason(self) -> Optional[str]:
        row = self._conn.execute(
            "SELECT frozen, reason FROM ledger_state WHERE id = 1"
        ).fetchone()
        return row["reason"] if row["frozen"] else None

    def _check_not_frozen(self) -> None:
        reason = self._frozen_reason()
        if reason is not None:
            raise LedgerFrozen(f"ledger is frozen: {reason}")

    def _freeze(self, reason: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE ledger_state SET frozen = 1, reason = ?, frozen_at = ? "
                "WHERE id = 1",
                (reason, _now()),
            )

    def freeze(self, reason: str) -> None:
        """Operator hook to freeze the ledger manually (e.g. on an external
        alarm)."""
        with self._lock:
            self._freeze(reason)

    def unfreeze(self) -> None:
        """Explicit operator action to clear a freeze. Never automatic — a
        freeze means a human must look before the ledger accepts writes again."""
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "UPDATE ledger_state SET frozen = 0, reason = NULL, "
                    "frozen_at = NULL WHERE id = 1"
                )

    # ----------------------------------------------------------------- #
    # Inspection helpers
    # ----------------------------------------------------------------- #
    def entries_for(self, account_id: str) -> List[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM entries WHERE account_id = ? ORDER BY id",
                (account_id,),
            ).fetchall()

    @staticmethod
    def _row_to_transfer(row: sqlite3.Row) -> Transfer:
        return Transfer(
            id=row["id"],
            idempotency_key=row["idempotency_key"],
            amount=row["amount"],
            src=row["src"],
            dst=row["dst"],
            created_at=row["created_at"],
        )

    def close(self) -> None:
        self._conn.close()
