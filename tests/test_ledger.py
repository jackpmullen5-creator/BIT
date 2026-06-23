"""Adversarial and failure-mode tests for the BIT ledger.

These exercise the load-bearing properties: balances are derived (never
stored), transfers net to zero, internal transfers can't move the aggregate,
clients can't overdraw or double-spend, idempotency holds, and reconcile()
freezes — hard — on any drift or log corruption.
"""

import pytest

from bit.ledger import (
    AccountError,
    HoldError,
    InsufficientFunds,
    Ledger,
    LedgerFrozen,
    OMNIBUS_ID,
    ReconciliationError,
    ValidationError,
)


@pytest.fixture
def ledger():
    lg = Ledger(":memory:")
    lg.open_account("alice")
    lg.open_account("bob")
    yield lg
    lg.close()


def fund(ledger, client, amount, key):
    """Simulate money entering BIT: omnibus contra -> client. (The boundary
    will drive this for real; here we use it to set up reconcilable state.)"""
    return ledger.transfer(OMNIBUS_ID, client, amount, key)


# --------------------------------------------------------------------------- #
# Derived balances & double-entry
# --------------------------------------------------------------------------- #
def test_transfer_moves_derived_balance(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.transfer("alice", "bob", 400, "t1")
    assert ledger.balance("alice") == 600
    assert ledger.balance("bob") == 400


def test_balance_is_derived_by_summing_the_log(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.transfer("alice", "bob", 400, "t1")
    # The reported balance must equal a raw sum of that account's log entries —
    # proving there is no separately stored number that could disagree.
    raw = sum(e["amount"] for e in ledger.entries_for("alice"))
    assert raw == ledger.balance("alice") == 600


def test_every_transfer_nets_to_zero(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.transfer("alice", "bob", 250, "t1")
    # Sum over ALL accounts is always exactly zero: money is only ever moved.
    assert sum(ledger.balances().values()) == 0


def test_funding_credit_and_omnibus_contra_mirror(ledger):
    fund(ledger, "alice", 1000, "f1")
    assert ledger.balance("alice") == 1000
    assert ledger.balance(OMNIBUS_ID) == -1000
    assert ledger.client_total() == 1000


# --------------------------------------------------------------------------- #
# The aggregate is sacred
# --------------------------------------------------------------------------- #
def test_internal_transfer_cannot_change_client_total(ledger):
    fund(ledger, "alice", 1000, "f1")
    before = ledger.client_total()
    ledger.transfer("alice", "bob", 999, "t1")
    assert ledger.client_total() == before == 1000


def test_funding_changes_client_total_defunding_reverses(ledger):
    fund(ledger, "alice", 1000, "f1")
    assert ledger.client_total() == 1000
    # Defunding: client -> omnibus contra.
    ledger.transfer("alice", OMNIBUS_ID, 300, "d1")
    assert ledger.client_total() == 700
    assert ledger.balance(OMNIBUS_ID) == -700


# --------------------------------------------------------------------------- #
# Clients can't conjure or double-spend money
# --------------------------------------------------------------------------- #
def test_client_cannot_overdraw(ledger):
    fund(ledger, "alice", 100, "f1")
    with pytest.raises(InsufficientFunds):
        ledger.transfer("alice", "bob", 101, "t1")
    # The rejected transfer left no trace.
    assert ledger.balance("alice") == 100
    assert ledger.balance("bob") == 0


def test_double_spend_second_leg_rejected(ledger):
    fund(ledger, "alice", 100, "f1")
    ledger.transfer("alice", "bob", 100, "t1")
    with pytest.raises(InsufficientFunds):
        ledger.transfer("alice", "bob", 1, "t2")


def test_non_positive_amount_rejected(ledger):
    fund(ledger, "alice", 100, "f1")
    with pytest.raises(ValidationError):
        ledger.transfer("alice", "bob", 0, "t1")
    with pytest.raises(ValidationError):
        ledger.transfer("alice", "bob", -5, "t2")


def test_boolean_amount_rejected(ledger):
    # bool is a subclass of int; True must not slip through as amount 1.
    fund(ledger, "alice", 100, "f1")
    with pytest.raises(ValidationError):
        ledger.transfer("alice", "bob", True, "t1")


def test_unknown_account_rejected(ledger):
    with pytest.raises(AccountError):
        ledger.transfer("alice", "nobody", 10, "t1")


def test_self_transfer_rejected(ledger):
    with pytest.raises(ValidationError):
        ledger.transfer("alice", "alice", 10, "t1")


# --------------------------------------------------------------------------- #
# Idempotency
# --------------------------------------------------------------------------- #
def test_idempotent_retry_posts_nothing_new(ledger):
    fund(ledger, "alice", 1000, "f1")
    first = ledger.transfer("alice", "bob", 400, "t1")
    second = ledger.transfer("alice", "bob", 400, "t1")
    assert first.id == second.id
    assert ledger.balance("alice") == 600
    assert ledger.balance("bob") == 400
    # Exactly two entries for that one transfer, not four.
    assert len(ledger.entries_for("bob")) == 1


def test_idempotency_key_reuse_with_different_details_rejected(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.transfer("alice", "bob", 400, "t1")
    with pytest.raises(ValidationError):
        ledger.transfer("alice", "bob", 401, "t1")


# --------------------------------------------------------------------------- #
# Reconciliation & freeze
# --------------------------------------------------------------------------- #
def test_reconcile_passes_when_matched(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.transfer("alice", "bob", 400, "t1")
    result = ledger.reconcile(core_omnibus_balance=1000)
    assert result.ok
    assert result.client_total == 1000


def test_reconcile_freezes_on_drift(ledger):
    fund(ledger, "alice", 1000, "f1")
    # Core says the omnibus holds 900 but the subledger thinks clients own 1000.
    with pytest.raises(ReconciliationError):
        ledger.reconcile(core_omnibus_balance=900)
    assert ledger.is_frozen()
    # A frozen ledger refuses all further writes.
    with pytest.raises(LedgerFrozen):
        ledger.transfer("alice", "bob", 1, "t1")


def test_reconcile_freezes_on_corrupted_log(ledger):
    fund(ledger, "alice", 1000, "f1")
    # Tamper directly with the log so entries no longer net to zero.
    ledger._conn.execute(
        "UPDATE entries SET amount = amount + 1 WHERE account_id = 'alice'"
    )
    ledger._conn.commit()
    with pytest.raises(ReconciliationError):
        # Even with a core figure that "matches" the tampered client total,
        # the internal-integrity check catches the corruption first.
        ledger.reconcile(core_omnibus_balance=1001)
    assert ledger.is_frozen()


def test_frozen_ledger_blocks_until_explicitly_cleared(ledger):
    ledger.freeze("manual halt")
    with pytest.raises(LedgerFrozen):
        ledger.open_account("carol")
    with pytest.raises(LedgerFrozen):
        ledger.transfer("alice", "bob", 1, "t1")
    ledger.unfreeze()
    # Now writes flow again.
    ledger.open_account("carol")
    assert "carol" in ledger.balances()


# --------------------------------------------------------------------------- #
# Holds (reservations that protect against double-spend across the boundary)
# --------------------------------------------------------------------------- #
def test_hold_reduces_available_not_balance(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 400, "h1")
    assert ledger.balance("alice") == 1000      # money has not moved
    assert ledger.available("alice") == 600      # but 400 is reserved


def test_held_funds_cannot_be_internally_spent(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 1000, "h1")
    # Every dollar is reserved for an in-flight defund; an internal transfer
    # of even a cent must be refused.
    with pytest.raises(InsufficientFunds):
        ledger.transfer("alice", "bob", 1, "t1")


def test_release_hold_restores_available(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 400, "h1")
    ledger.release_hold("h1")
    assert ledger.available("alice") == 1000
    ledger.transfer("alice", "bob", 1000, "t1")  # now spendable again


def test_settle_hold_creates_debit_and_is_idempotent(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 400, "h1")
    t1 = ledger.settle_hold("h1", OMNIBUS_ID, "s1")
    assert ledger.balance("alice") == 600
    assert ledger.client_total() == 600
    # Re-settling returns the same transfer; it does not move money twice.
    t2 = ledger.settle_hold("h1", OMNIBUS_ID, "s1")
    assert t1.id == t2.id
    assert ledger.balance("alice") == 600


def test_place_hold_is_idempotent(ledger):
    fund(ledger, "alice", 1000, "f1")
    h1 = ledger.place_hold("alice", 400, "h1")
    h2 = ledger.place_hold("alice", 400, "h1")
    assert h1.id == h2.id
    assert ledger.available("alice") == 600  # reserved once, not twice


def test_cannot_hold_more_than_available(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 700, "h1")
    with pytest.raises(InsufficientFunds):
        ledger.place_hold("alice", 400, "h2")  # only 300 left


def test_settled_hold_cannot_be_released(ledger):
    fund(ledger, "alice", 1000, "f1")
    ledger.place_hold("alice", 400, "h1")
    ledger.settle_hold("h1", OMNIBUS_ID, "s1")
    with pytest.raises(HoldError):
        ledger.release_hold("h1")
