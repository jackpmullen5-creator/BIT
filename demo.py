"""A narrated walk through BIT, in plain English.

Run it:

    python demo.py

It moves real (pretend) money through the system the way a person would think
about it — fund two clients, make an instant weekend transfer between them,
defund one, survive a core call that dies mid-flight, and finally watch the
ledger FREEZE when the books don't match. After every step it prints the two
numbers that must always be equal: what the clients own, and what the bank's
core says is in the omnibus.

Nothing here is hidden behind the test runner — what you see is the same code
the tests exercise.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from bit.boundary import Boundary  # noqa: E402
from bit.ledger import Ledger, ReconciliationError, OMNIBUS_ID  # noqa: E402
from bit.mock_core import CoreResult, MockCore  # noqa: E402


def usd(cents):
    return f"${cents / 100:,.2f}"


def scene(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show(lg, core, note=""):
    """Read-only snapshot. Compares the two numbers but does NOT run the
    freezing reconcile() — that is called explicitly where the demo means it."""
    bals = lg.balances()
    clients = {k: v for k, v in bals.items() if k != OMNIBUS_ID}
    line = "  ".join(f"{name}={usd(bal)}" for name, bal in sorted(clients.items()))
    print(f"  subledger:  {line}")
    print(f"  client total (owned by clients) : {usd(lg.client_total())}")
    print(f"  core omnibus (cash at the bank) : {usd(core.omnibus_balance())}")
    match = lg.client_total() == core.omnibus_balance()
    print(f"  books match: {'YES' if match else 'NO'}")
    if note:
        print(f"  note: {note}")


def reconcile_ok(lg, core):
    """Actually run the invariant check and prove it passes."""
    result = lg.reconcile(core.omnibus_balance())
    print(f"  reconcile(): OK — clients own {usd(result.client_total)}, "
          f"core holds {usd(result.core_omnibus)}")


def main():
    lg = Ledger(":memory:")
    lg.open_account("alice")
    lg.open_account("bob")

    core = MockCore()
    core.open_dda("alice", 1_000_00)   # Alice's checking account: $1,000.00
    core.open_dda("bob", 1_000_00)     # Bob's checking account:   $1,000.00
    boundary = Boundary(lg, core)

    scene("1. Start of day — no money has entered BIT yet")
    show(lg, core)

    scene("2. Alice funds $500 and Bob funds $300 into BIT (DDA -> BIT)")
    print("  Cash moves from each client's bank checking account into the")
    print("  shared omnibus, and their BIT subaccount is credited to match.")
    boundary.fund("alice", 500_00, "fund-alice-1")
    boundary.fund("bob", 300_00, "fund-bob-1")
    show(lg, core)
    reconcile_ok(lg, core)

    scene("3. Sunday, 3:14 AM — Alice sends Bob $250, instantly")
    print("  No ACH, no wire, no waiting for Monday. The money never leaves")
    print("  the bank's balance sheet, so this is just one subledger write.")
    print("  Watch the omnibus total NOT move — internal transfers can't.")
    lg.transfer("alice", "bob", 250_00, "send-alice-bob-1")
    show(lg, core)

    scene("4. Bob defunds $400 back out to his checking account (BIT -> DDA)")
    print("  A hold is placed first (so the money can't be double-spent),")
    print("  then the cash leaves the omnibus, then the hold settles.")
    boundary.defund("bob", 400_00, "defund-bob-1")
    show(lg, core)

    scene("5. A core call dies mid-funding — UNCERTAIN")
    print("  Alice funds another $200, but the core connection drops without")
    print("  telling us whether the post landed. BIT does NOT guess. It parks")
    print("  the crossing in NEEDS_CORE_QUERY. (Here the cash actually DID")
    print("  land — an 'orphan credit': money in the omnibus with no owner.)")
    core.fail_next(CoreResult.UNCERTAIN, applied=True)
    c = boundary.fund("alice", 200_00, "fund-alice-2")
    print(f"\n  crossing state: {c.state.value.upper()}")
    show(lg, core, note="client total < omnibus — recovery has not run yet")

    scene("6. Recovery runs — it ASKS the core 'did that post?' and finishes")
    print("  recover() should run continuously and on every startup. It")
    print("  queries the core by reference, sees POSTED, and completes the")
    print("  subledger mirror. The orphan now has its owner.")
    boundary.recover()
    print(f"  crossing state: {boundary.crossing('fund-alice-2').state.value.upper()}")
    show(lg, core)
    reconcile_ok(lg, core)

    scene("7. What happens if the books ever disagree — the FREEZE")
    print("  Suppose the core reports $1.00 LESS than the subledger thinks")
    print("  clients own. Rather than drift (the Synapse failure: ~$85M that")
    print("  couldn't be matched to owners), BIT freezes — hard.")
    phantom = core.omnibus_balance() - 100
    try:
        lg.reconcile(phantom)
    except ReconciliationError as e:
        print(f"\n  reconcile against a wrong omnibus of {usd(phantom)}:")
        print(f"  -> {e}")
    print(f"\n  ledger frozen? {lg.is_frozen()}")
    try:
        lg.transfer("alice", "bob", 1, "post-freeze")
    except Exception as e:
        print(f"  any further write is refused: {type(e).__name__}: {e}")

    print("\nA frozen ledger is a caught problem. A silently drifting one is a")
    print("disaster. That trade is the whole point of BIT.\n")


if __name__ == "__main__":
    main()
