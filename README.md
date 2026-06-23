# BIT — Burling Instant Transfer

Phase 1 prototype of an internal 24/7 instant book-transfer system for Burling
Bank. Lets Burling clients move funds between each other instantly, any hour,
any day, without touching ACH or Fedwire — because the money never leaves
Burling's balance sheet, a transfer is just a database write.

This is the same structure as Silvergate's SEN, Signature's Signet, and
Customers Bank's cubiX: one omnibus account at the core holds the pooled cash,
a subledger tracks whose money is whose, and transfers are double-entry moves in
the subledger.

> **Status: prototype.** This is the *buildable* part of the system — the ledger
> and the boundary state machine. It is NOT production banking software. The
> hard, unsolved parts (BSA/AML monitoring, FDIC pass-through structuring, live
> core integration) are described under "What this is NOT" below. A clean repo
> with passing tests should not be mistaken for closeness to production.

## Run it

```bash
python -m pytest -q          # full suite
```

No dependencies beyond pytest. SQLite is used for zero-setup portability; the
schema and transaction discipline map to Postgres (see Production notes).

## The one rule everything depends on

**Sum of all client subaccount balances == BIT omnibus balance at the core.**
Always. This invariant is checked continuously. Internal transfers net to zero
and cannot change the aggregate; only money crossing the bank boundary moves it.

If the equality ever breaks by a cent, the system **freezes** rather than drift.
A frozen ledger is a caught problem. A silently drifting one is the Synapse
collapse (~$85M in customer funds that couldn't be matched to owners).

## Architecture

```
src/bit/
  ledger.py      The core double-entry ledger. Immutable append-only log is the
                 source of truth; balances are DERIVED by summing it, never
                 stored as mutable numbers. reconcile() enforces the invariant
                 and freezes on drift. This is the heart of the system.

  mock_core.py   Stand-in for Burling's real core. Models the client DDA
                 accounts and the omnibus, and the three ways a core call can
                 end: clean success, clean reject, and UNCERTAIN (the call dies
                 not knowing if the post happened). Replace with the real core
                 adapter in Phase 3.

  boundary.py    The BIT<->core boundary state machine. Funding (DDA->BIT) and
                 defunding (BIT->DDA) each require two writes in two systems that
                 cannot share one atomic transaction. This handles the ordering,
                 the pending/hold states, and the recovery that drives any
                 half-completed crossing to a correct terminal state.
```

## Key design decisions

**The log is truth, not the balances.** Balances are a computed view over an
append-only `entries` table. A corrupted balance can always be rebuilt from the
log; there is deliberately no "update the balance" path that could silently
destroy truth.

**Double-entry, nets to zero.** Every transfer writes two log lines summing to
zero, so internal activity cannot create or destroy money.

**Boundary ordering rule: never let money be spendable before it is real.**
- *Funding (DDA -> BIT):* core leg first, then subledger mirror. If we crash
  between, money sits in the omnibus with no owner — caught as an orphan credit
  and completed from the durable intent record. The client never sees money they
  can't yet spend.
- *Defunding (BIT -> DDA):* subledger hold first (so no double-spend), then core
  leg, then settle. If we crash after the core posts, the hold is still open —
  caught and settled. The client never accesses money that already left.

**The uncertain case is never guessed.** If a core call dies without a clean
answer, the crossing parks in `NEEDS_CORE_QUERY`. Recovery asks the core "did
ref X post?" and drives it to the correct terminal state. Always query; never
assume.

**Idempotency everywhere.** Every transfer and every crossing carries a key.
Retries post nothing new.

## What this is NOT (the honest list)

1. **No BSA/AML layer.** A 24/7 rail serving trading / digital-asset / cannabis
   clients needs real-time transaction monitoring, sanctions screening on both
   parties, velocity/structuring rules, and a hold/review workflow before a
   transfer posts. This is the largest build item and the heaviest ongoing
   operational load — heavier than the ledger — and it lands on a two-person BSA
   team. Phase 2.

2. **No live core integration.** `mock_core.py` is a stand-in. How the real core
   exposes posting and balance reads (batch file, API, manual journal) shapes the
   entire Phase 3 go-live and the recovery cadence.

3. **FDIC pass-through insurance is unaddressed.** Per-client coverage on pooled
   omnibus funds requires specific titling and recordkeeping. Confirm with
   counsel before any client funds depend on it.

4. **SQLite, not Postgres.** Fine for the prototype; production wants Postgres
   with SERIALIZABLE isolation and BIGINT minor units.

## Production notes (Phase 3 targets)

- **Postgres migration:** the three tables (`accounts`, `transfers`, `entries`)
  plus `crossings` and `holds` port directly. Use `SERIALIZABLE` isolation and
  rely on row locks / unique constraints instead of the app-level lock used here.
  Keep amounts in BIGINT minor units. Add `NOT NULL` and check constraints as
  written.
- **Durability:** append-only `entries` with synchronous replication,
  point-in-time recovery, off-box backups, and a *tested* restore. A backup
  never restored from is a rumor.
- **Shadow mode:** run in parallel against real account activity, reconciling
  against the core every cycle, until reconciliation holds clean for a sustained
  period before a single real dollar depends on it.
- **Recovery cadence:** `Boundary.recover()` should run continuously and on every
  startup, not just on demand.

## Phasing

- **Phase 1 (this repo):** ledger + boundary state machine, proven against
  adversarial and failure-mode tests. No live money.
- **Phase 2:** BSA/AML monitoring and hold/review workflow.
- **Phase 3:** real core adapter, shadow run, then a small pilot cohort
  (trading / digital-asset clients first — they have the genuine weekend /
  after-hours settlement pain).

## Open questions before Phase 3

1. What core does Burling run, and how does it expose posting + balance reads?
2. FDIC pass-through: confirm titling and recordkeeping with counsel.
3. Omnibus liquidity policy: ensuring outbound demand is always covered.
