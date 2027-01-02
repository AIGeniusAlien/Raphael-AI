# Explicit source withdrawal audit — January 1, 2027 (Eastern)

## Baseline and recovered CI

PR #47 remote `4a531155799ce284249ed0e71bb2d65de1a087f5`,
local `e5c1e50c3790889ecdbe01656bbf675f6bb97d6c`, tree
`fc9a4f249cf623d3fadf12a14204bff0e2505870`.
[Run 53243005923](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53243005923)
passed integrated regression (833 Python outcomes, 123 Node, 14 actual
Chromium, six mobile-source tests, nine supported isolated gates, three
documented skips), scoped dependency audit, and engineering watch.
Native simulator was still running when recovered; fresh status must be
checked separately. No clinical or physical-device acceptance follows.

## Bounded engineering increment

Explicit withdrawal of a pending source lacked a review receipt. The existing
generic revocation event was not consulted by the original-intake membership
gate, so a status-only rollback to pending could allow new approval. A
reviewed source with a conflicting explicit revocation event likewise could
appear approved if the other current checks passed.

- New explicit revocation event resource binds the source's immutable intake
  header digest and withdrawal actor. It remains in the existing exact-session
  transaction with source/FTS withdrawal. Repeated withdrawal is idempotent
  with respect to the original terminal audit; no damaged event is overwritten.
- Tenant intake/inventory membership reconciles recorded explicit withdrawals
  (up to 4,000 events; separate 1,000-source intake bound). Withdrawn status
  is required even for old generic events. Malformed, duplicate exact, mixed
  legacy/exact or orphan events block intake, approval and inventory. Matched
  approved retrieval/citation/role dispatch checks the relevant withdrawal
  records; unrelated healthy retrieval remains available for pending damage.
- Historical repeated generic events remain membership-only; no historical
  exact digest is fabricated. A malformed header still permits safe withdrawal
  with a generic terminal marker, not a claimed exact-byte attestation.
- Clinician detail identifies a withdrawal/intake integrity problem and
  suppresses ordinary approval without disabling safe withdrawal.
- Automatic quarantine/supersession remains governed by existing exact
  receipt/monitoring and identity gates; this increment specifically covers
  explicit endpoint withdrawals, including pending-only sources.

This is not an independently tamper-proof log: all copies share SQLite
trust, and removal of the only explicit withdrawal marker followed by source
status rollback is outside the demonstrated detection guarantee for a
never-reviewed source. Generic legacy events have no exact digest, and a
coordinated alteration of audit and source cannot be independently verified.
No clinical validity, license verification, research treatment efficacy or
canonical requirement promotion is claimed.

## Verification

Six new synthetic API/role cases cover pending manual and ClinVar withdrawal
rollback, legacy repeated events, exact duplicate/actor/orphan and budget,
safe withdrawal, tenant isolation, unaffected healthy retrieval and both
role provider abstention. All six pass. Initial 29-case focused suite passed
before the last new case; 123 Node cases pass. Traceability and platform
acceptance views report 1,169 requirements; strict founder completion exits
2 as expected. Full exact local and fresh integrated CI results tracked in
the draft PR. Initial test import errors caused by missing SQLAlchemy were
addressed through pinned dependency installation.

No actual medical source network/provider requests, real patient data,
proprietary Beam material, Claude review, billing, Apple purchases, live
deployment or protected merge occurred. Founder PDFs not independently
re-read here; preserved source-derived audit and applicable directive
requirements govern this bounded increment.
