# Exact source review and terminal lifecycle audit — January 1, 2027 (Eastern)

## Recovered baseline

Draft PR #46 remote `59e45ff58f634f1f51cf4de909bb3ee28b3bcba7`,
local `a3838b5e4199b372c9f4d449cd11fdfb6f204ff3`, identical tree
`8e29fb2b5ede1f69de6776d96633c469d17a2e76`.
[Run 53237177924](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53237177924)
tested merge ref `6bbcef30d725473a826782e578be835d353ad0c6` with zero file
differences. Regression 164863802137 passed 824 Python, 122 Node,
14 actual Chromium, six mobile-source tests, nine supported isolated checks
and three documented skips. Dependency audit 164863801892 passed (no
broken requirements, no known vulnerabilities in scoped audit, CPU
advisory status no_public_advisories); engineering watch 164863802243 passed.
Native simulator 164863802178 was cancelled during compile and test after
successful simulator/backend preparation; logs unavailable, no exact-head
test count or completed cleanup evidence. Prior PR #45 had 32 native passes.
Do not interpret a cancellation as either a test failure or a pass.

## Bounded increment

The original review receipt was separately persisted and hashed, but its
generic audit marker only identified the reviewer/source. A coherent
rewrite of review time and both receipt hashes could retain the same audit.
Similarly, rehashing a closed receipt as approved, restoring the source flag
and FTS membership could resurrect a withdrawn source. Original source intake
audits and existing registry/quarantine receipts do not by themselves pin
the review time or every receipt disposition.

- New approval audit resource `evidence_review:v1:<approval_sha256>`
  commits alongside the original exact receipt and FTS changes. Validate
  reviewer actor, original receipt hash and source membership at matched
  search/citation, role model dispatch, terminology and historical inventory.
  An idempotent valid approval leaves the original audit and receipt unchanged.
- Each valid post-review supersession or revocation (including automatic
  registry quarantine/alias withdrawal) records a separately hashed
  `close_evidence_review_receipt` event in the same transaction, binding
  approval digest, terminal state, closure actor (nullable for automatic
  startup reconciliation) and time. Superseded can transition to revoked
  but revoked cannot reopen; retries do not add duplicate closures.
- Reconcile audit events by tenant, including malformed resource types
  rather than filtering them away. Require one approval event per receipt,
  at most two ordered closure events and closed-state consistency. Tenant
  scans are bounded at 1,000 receipts/source versions/original approval
  events and 2,000 closure events; orphan, missing (for new receipts),
  duplicate, modified or misordered closure events fail closed without
  partial retrieval or coverage. A matched source still must satisfy its
  original intake, version/chunk, review, and registry-specific safety gates.
- Older generic receipt anchors remain membership-only, explicitly labeled
  in the source detail; no digest or closure history is invented. Existing
  valid receipt-backed legacy approvals can continue under previous
  eligibility checks; a new valid closure is recorded when one transitions.
  Previously closed legacy receipts stay ineligible and are not backfilled.
  Safe withdrawal still clears the source/index when a receipt is damaged;
  the damaged audit/receipt is not rewritten and the unresolved mismatch
  continues to block eligibility. A pending-only withdrawal without a
  receipt is outside this receipt-specific closure increment.

Both audit markers and receipts share the local SQLite trust boundary.
Coordinated edits or erasure of every copy and marker, downgrading a
versioned approval marker to the generic legacy shape, or loss of unpinned
legacy history cannot be independently authenticated here. This is not an
external anti-rollback ledger, source rights review, clinical evidence
validation, clinical currency assessment or specialty competence claim.
No canonical requirement status changes.

## Software verification

Eight new synthetic SQLite/role tests, one new pure lifecycle test and one
new frontend controller test; existing actual Chromium journey extended
to display the original exact approval audit. Fixtures exercise genomic
PubMed, ClinVar HBB and ClinicalTrials.gov gene therapy, coherent reviewer
time rehash, coherent withdrawn-state restoration, ordered supersession/
revocation and quarantine, missing/duplicate/orphan/altered audit,
idempotency, safe withdrawal, legacy compatibility and patient/clinician
provider-dispatch abstention. All eight new API/role cases and five pure
receipt cases passed; 123 Node tests passed (including required standalone
frontend suite), six mobile-source cases and structural audit passed.
Traceability and platform acceptance checks report 1,169 requirements;
strict founder completion exits 2 as expected. Full local regression and
fresh candidate CI are separately tracked in the review PR.

No real patient data, source/provider network requests, proprietary Beam
material, live deployment, protected merge, billing, Apple purchases,
Claude review or clinical validation occurred.
