# January 1 — exact local routine monitoring history

Base draft PR #38, head `9f74bab6b6533fbe75f3d6e45d32eaf2fda1a23a`, tree
`dddd01ef327b812e62d279e0769cd6a51ce36eed`.
[Run 53167459950](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53167459950):
764 Python, 114 Node, 13 Chromium, six mobile-source and nine isolated gates
passed; dependency audit and engineering watch passed. The separate native
job 164641654382 was cancelled without recorded steps; no new native result.
Prior PR #37 completed all four jobs including 32 actual native cases,
clipboard and zero-session/provider cleanup. Software verification only.

## Bounded gap and implementation

Latest-observation integrity alone could not detect deletion or coherent
rewriting of an older unchanged comparison, or deletion of all routine rows
that silently returned the initial snapshot as the monitoring state. Each
explicit unchanged observation now records an exact canonical hashed receipt
plus a separate audit marker, atomically with its original observation and
audit event. The receipt binds source ID/URL, tenant, exact source version,
original and routine snapshot hashes, observation ID, actor and timestamps,
original audit ID and marker ID. No source body or bearer token is duplicated.
Read checks reconcile every routine observation, original audit event,
receipt and marker, requiring strictly increasing chronological comparisons,
matching actor/tenant and exact metadata identity. A subsequent changed
quarantine must follow all prior routine observations; its independently
recorded quarantine receipt remains the separate safety hold.

Clinician source detail/list/history, packet source lineage, approval and
observation retries, exact registry checks, matched local retrieval/current
citations, inventory, roles' evidence context and terminology/procedure
lineage use the checked routine history. Missing or altered history fails
closed instead of reporting its age as verified. A failed historical routine
check is scoped to the affected source: withdrawal stays available and an
unmatched closed damaged routine source does not disable ordinary healthy
retrieval. Full inventory and historical detail still require integrity
review. No change to metadata comparison semantics, recheck cadence,
source rights, clinical currency or current approved-only policy.

## Legacy history and limits

First additive schema creation reconciles only coherent existing unchanged
history and its actual source approval/observation audit lineage. It records
`legacy_audit_reconciled` at migration time with actor-null markers, not
new human attestations. Damaged/over-budget legacy records are left unpinned
and affected reads fail closed; startup and safe withdrawal remain available.
Subsequent startup never backfills missing receipts. A lost table with any
retained newer marker is not treated as a virgin legacy migration. The
per-source bound is 100 routine records, each at most 32 KiB snapshot and
16,000 canonical receipt bytes; first migration scans at most 5,000
observations/32 MiB and 1,000 source histories. Performance at maximum bounds
not validated. These receipts and audit records share the local database
trust boundary; they do not prevent coordinated privileged rewrites or full
rollback, or prove historical bytes before migration.

Synthetic tests cover deleted old observations despite valid latest metadata,
coherent timestamp rehash, missing receipts/history despite audit anchors,
deduplicated append, legacy reconciliation and damaged migration, preserved
safe withdrawal and isolation, PubMed genomic and ClinVar enriched routine
metadata, and both role provider blocks. Fresh exact CI required.
No source or provider network calls, proprietary Beam materials, real
patient data, clinical validation, billing, deployment or protected merge.
Canonical requirements unchanged.
