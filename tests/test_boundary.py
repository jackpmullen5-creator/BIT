"""Failure-mode tests for the BIT <-> core boundary.

The boundary's whole reason to exist is surviving the cases where the two
systems disagree: a clean reject, an uncertain core call, and an outright crash
between the two legs. Each of those is exercised here, and in every case the
end state must reconcile: sum(client balances) == core omnibus cash.
"""

import pytest

from bit.boundary import Boundary, BoundaryCrash, State
from bit.ledger import InsufficientFunds, Ledger
from bit.mock_core import CoreResult, MockCore


@pytest.fixture
def env():
    lg = Ledger(":memory:")
    lg.open_account("alice")
    lg.open_account("bob")
    core = MockCore()
    core.open_dda("alice", 5000)  # each client's DDA holds cash at the core
    core.open_dda("bob", 5000)
    boundary = Boundary(lg, core)
    yield lg, core, boundary
    lg.close()


def assert_reconciles(lg, core):
    result = lg.reconcile(core.omnibus_balance())
    assert result.ok
    assert not lg.is_frozen()


# --------------------------------------------------------------------------- #
# Happy paths
# --------------------------------------------------------------------------- #
def test_funding_happy_path(env):
    lg, core, b = env
    c = b.fund("alice", 1000, "F1")
    assert c.state is State.SETTLED
    assert core.omnibus_balance() == 1000      # cash pulled into omnibus
    assert core.balance("alice") == 4000        # out of alice's DDA
    assert lg.balance("alice") == 1000          # mirrored to her subaccount
    assert_reconciles(lg, core)


def test_defunding_happy_path(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    c = b.defund("alice", 400, "D1")
    assert c.state is State.SETTLED
    assert core.omnibus_balance() == 600        # cash pushed back out
    assert core.balance("alice") == 4400
    assert lg.balance("alice") == 600
    assert lg.available("alice") == 600          # hold settled, not lingering
    assert_reconciles(lg, core)


def test_end_to_end_sequence_reconciles(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    b.fund("bob", 500, "F2")
    lg.transfer("alice", "bob", 200, "T1")       # instant internal book transfer
    b.defund("bob", 300, "D1")
    assert lg.client_total() == 1200
    assert core.omnibus_balance() == 1200
    assert_reconciles(lg, core)


# --------------------------------------------------------------------------- #
# Clean reject: nothing moves
# --------------------------------------------------------------------------- #
def test_funding_reject_moves_nothing(env):
    lg, core, b = env
    core.fail_next(CoreResult.REJECT)
    c = b.fund("alice", 1000, "F1")
    assert c.state is State.REJECTED
    assert core.omnibus_balance() == 0
    assert lg.client_total() == 0
    assert_reconciles(lg, core)


def test_defunding_reject_releases_hold(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    core.fail_next(CoreResult.REJECT)
    c = b.defund("alice", 400, "D1")
    assert c.state is State.REJECTED
    assert core.omnibus_balance() == 1000        # never left
    assert lg.available("alice") == 1000          # hold released, funds freed
    assert_reconciles(lg, core)


# --------------------------------------------------------------------------- #
# Uncertain core call: park, never guess, then recover() by querying the core
# --------------------------------------------------------------------------- #
def test_funding_uncertain_but_posted_recovers(env):
    lg, core, b = env
    core.fail_next(CoreResult.UNCERTAIN, applied=True)   # cash DID land
    c = b.fund("alice", 1000, "F1")
    assert c.state is State.NEEDS_CORE_QUERY
    # Orphan credit: cash is in the omnibus with no subledger owner yet.
    assert core.omnibus_balance() == 1000
    assert lg.client_total() == 0
    # Recovery asks the core, sees POSTED, completes the mirror.
    b.recover()
    assert b.crossing("F1").state is State.SETTLED
    assert lg.balance("alice") == 1000
    assert_reconciles(lg, core)


def test_funding_uncertain_not_posted_recovers(env):
    lg, core, b = env
    core.fail_next(CoreResult.UNCERTAIN, applied=False)  # cash did NOT land
    c = b.fund("alice", 1000, "F1")
    assert c.state is State.NEEDS_CORE_QUERY
    assert core.omnibus_balance() == 0
    # Recovery asks the core, sees NOT_POSTED, safely retries the core leg.
    b.recover()
    assert b.crossing("F1").state is State.SETTLED
    assert core.omnibus_balance() == 1000
    assert lg.balance("alice") == 1000
    assert_reconciles(lg, core)


def test_defunding_uncertain_holds_funds_then_recovers(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    core.fail_next(CoreResult.UNCERTAIN, applied=False)
    c = b.defund("alice", 1000, "D1")
    assert c.state is State.NEEDS_CORE_QUERY
    # The hold is still open, so the funds cannot be double-spent meanwhile.
    assert lg.available("alice") == 0
    with pytest.raises(InsufficientFunds):
        lg.transfer("alice", "bob", 1, "T1")
    b.recover()
    assert b.crossing("D1").state is State.SETTLED
    assert lg.balance("alice") == 0
    assert_reconciles(lg, core)


# --------------------------------------------------------------------------- #
# Crash between the two legs
# --------------------------------------------------------------------------- #
def test_funding_crash_between_legs_leaves_orphan_then_recovers(env):
    lg, core, b = env
    b.crash_after_core_post = True
    with pytest.raises(BoundaryCrash):
        b.fund("alice", 1000, "F1")
    # Core leg posted, subledger mirror never ran: an orphan credit. If we
    # reconciled now it would FREEZE — which is the point of running recovery
    # continuously.
    assert core.omnibus_balance() == 1000
    assert lg.client_total() == 0
    assert b.crossing("F1").state is State.STARTED
    b.recover()
    assert b.crossing("F1").state is State.SETTLED
    assert lg.balance("alice") == 1000
    assert_reconciles(lg, core)


def test_defunding_crash_after_core_post_leaves_hold_then_recovers(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    b.crash_after_core_post = True
    with pytest.raises(BoundaryCrash):
        b.defund("alice", 400, "D1")
    # Cash already left the omnibus, but the subledger debit never settled.
    # The hold is still open, so the money is not accessible to the client.
    assert core.omnibus_balance() == 600
    assert lg.balance("alice") == 1000
    assert lg.available("alice") == 600
    assert b.crossing("D1").state is State.HELD
    b.recover()
    assert b.crossing("D1").state is State.SETTLED
    assert lg.balance("alice") == 600
    assert_reconciles(lg, core)


def test_defunding_crash_before_core_post_recovers(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    b.crash_after_hold = True
    with pytest.raises(BoundaryCrash):
        b.defund("alice", 400, "D1")
    # Hold placed, core leg never attempted.
    assert core.omnibus_balance() == 1000
    assert lg.available("alice") == 600
    assert b.crossing("D1").state is State.HELD
    b.recover()
    assert b.crossing("D1").state is State.SETTLED
    assert core.omnibus_balance() == 600
    assert lg.balance("alice") == 600
    assert_reconciles(lg, core)


# --------------------------------------------------------------------------- #
# Idempotency
# --------------------------------------------------------------------------- #
def test_funding_is_idempotent(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    b.fund("alice", 1000, "F1")  # retry with same key
    assert core.omnibus_balance() == 1000        # core posted once
    assert lg.balance("alice") == 1000            # mirrored once
    assert_reconciles(lg, core)


def test_recover_is_a_noop_when_all_settled(env):
    lg, core, b = env
    b.fund("alice", 1000, "F1")
    b.defund("alice", 400, "D1")
    assert b.recover() == []                      # nothing in flight
    assert_reconciles(lg, core)
