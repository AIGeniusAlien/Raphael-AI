# January 1 — durable exact local evidence review receipts

Base: draft PR #35, remote head
`f0e8ea0ba5bc3f2dabe7a8a67de58d5dd1c12ca9`, completed run
[53146045611](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53146045611).
736 Python, 113 Node, 13 Chromium, six mobile source tests, nine supported
isolated gates; scoped dependency audit (no known vulnerabilities), engineering
watch, and actual native 31 development plus one consumer-candidate tests
(32/32, zero failures/skips). Both native backend cleanups recorded zero
remaining synthetic sessions and zero provider requests; 17 simulator PNG
attachments exported. This is software verification, not clinical validation.

## Bounded gap and implementation

Local SQLite source review previously relied on an approved flag, mutable
reviewer/date fields, and self-consistent source version/chunk/FTS hashes.
Complete deletion of an approved source and its index, or coherent replacement
of all source hashes, could escape those checks. Genomic medicine, ClinVar,
gene therapy and ClinicalTrials.gov linked excerpts use this same path.
Each explicit clinician approval now records the exact version, source identity,
content digest, linked discovery snapshot digest (or null for manual intake),
creator and reviewer account/time in a separate canonical hashed receipt row
and a distinct audit anchor, in the same write transaction as approval/indexing.
No text or receipt token is copied into the receipt. Repeated valid approval
repairs the existing index without changing the original receipt or reviewer.
Supersession, revocation and observed quarantine close the receipt's state
without rewriting original approval bytes. Existing hold and registry identity
checks remain in force. Missing active versions, unrecorded approvals,
missing/duplicate audit anchors and inconsistent receipt lifecycle state block
tenant-local search, inventory and currently resolvable citation responses.
Full exact version matching is required for matched source, registry check,
observation, role dispatch/history, terminology and procedure eligibility.
Unrelated nonmatching source bodies are not pulled into search verification.
A receipt is a local review record, not proof of clinical accuracy, source truth,
license validation, broad specialty competence or an external attestation.

## Migration and withdrawal

Schema initialization is additive and deliberately does not manufacture review
receipts for older approved sources. An older active approval lacking a receipt
and new audit anchor blocks the tenant's local retrieval/coverage until the
clinician explicitly reviews the exact version and permission again via the
existing Approve action or withdraws the source. The browser detail displays the
required action and sends the exact version digest for manual as well as linked
sources. Initial manual intake/approval API compatibility is retained. If a
receipt is damaged or a previously recorded anchor has lost its receipt,
ordinary reapproval cannot silently repair history. Safe revocation remains
available; unresolved receipt/anchor corruption can continue to block the
tenant and requires authorized integrity recovery. Do not auto-delete history.
Existing separate pinned Qdrant manifest remains unchanged.

## Scope and verification

Synthetic-only tests exercise all three linked providers (including PubMed
genomic and gene therapy topics, ClinVar versioned metadata and trials/base
editing), whole-document disappearance with healthy remaining evidence,
coherent discovery topic/hash rewrite, lost receipt/audit anchor, explicit
legacy review, exact idempotent review, supersession/quarantine, and both
role provider blocks. Browser tests cover legacy and damaged receipt states
and exact manual re-review. Fresh candidate CI required.

The receipt and its audit anchor are separately persisted in the same database,
not an independently pinned/signed authority. A privileged writer who changes
all copies, configuration or history could defeat them; there is no external
anti-rollback ledger. Complete licensed specialty corpus, proactive source
monitoring, independent source-rights/clinical review and clinical benchmarking
remain open; no real registry fetch, clinical claim, patient data, Beam
materials, live deployment, protected merge, billing or Claude review.
Canonical requirement states remain unchanged.
