# January 1 — independently pinned curated source review receipts

Base PR #34 exact remote head `73d33dfe2b3c23aede7e809baf9156b41f21d626`.
Run 53142845433 succeeded: 722 Python, 113 Node, 13 Chromium, six mobile
source tests, nine supported isolated checks (three explicit skips),
scoped dependency audit (no known vulnerabilities), engineering-watch
and actual iOS simulator (31 development plus one consumer candidate,
zero failures/skips; clipboard verified on first attempt). No clinical
validation or physical-device/distribution acceptance.

## Bounded gap

Previously, a completely deleted Qdrant document was indistinguishable
from a document never indexed; a structurally valid addition or coherent
metadata replacement could also pass internal lineage checks. The curated
CDC path now requires a separately stored, operator-pinned reviewed
manifest. Every current document version, its provenance/scope/rights
metadata, ordered excerpt IDs, acquisition metadata and full payload
SHA-256 are bound to a deterministic snapshot. Search, coverage, direct
citation and all existing fresh provider/critic/history gates compare
the entire observed eligible inventory with that exact expected snapshot.
A missing/extra document, altered payload, absent receipt or wrong pin
fails closed before query embedding or conversational provider use.

## Review and activation protocol (future authorized operator only)

Separate local files, outside the source tree, trusted operator storage:

1. `python -m curated_evidence --prepare-manifest /private/new-proposal.json`
   reads the configured index without embedding/write, verifies current
   payloads and creates a new pending proposal. It contains exact source
   metadata, chunk identities/digests and added/removed/changed/unchanged
   URL lists relative to the currently configured reviewed receipt (empty
   predecessor only for a deliberate initial baseline).
2. Operator independently inspects the proposal, exact source, permission
   and change list. A missing expected source is an explicit removal,
   not silently ignored. If there is any uncertainty, leave retrieval
   blocked. The proposal digest must be provided exactly.
3. `python -m curated_evidence --approve-manifest /private/new-proposal.json --proposal-sha256 EXACT_PROPOSAL_DIGEST --reviewer "OPERATOR_LABEL" --attest-manifest-review --receipt-out /private/new-receipt.json`
   rereads the index and requires the same proposal, exact predecessor,
   explicit review attestation and a new file. It refuses stale proposals,
   duplicate output paths or changed contents. It creates a receipt; it
   does not write Qdrant, activate itself or authenticate a clinical reviewer.
4. Deliberately configure both `RAPHAEL_CURATED_MANIFEST_PATH` and
   `RAPHAEL_CURATED_MANIFEST_SHA256` to the selected new receipt and its
   reported canonical digest. Preserve prior immutable receipt files/pins
   for review. `python -m curated_evidence --check-manifest` verifies
   current indexed coverage against that receipt without embedding.

The existing explicit ingest/withdraw commands remain separate; if indexed
state changes, the existing receipt no longer permits retrieval until a
replacement is independently reviewed and configured. Even a withdrawal
blocks the unmatched inventory rather than silently permitting a changed
catalog; an explicitly reviewed empty inventory can abstain normally.
An existing deployment configured for Qdrant must provision this local
receipt and pin before using the new code; no automatic trust migration.
Local SQLite and non-curated legacy pathways retain their existing guards.

## Verification and limitations

Pure receipt tests and real local Qdrant/SQLite role faults exercise
complete document loss, unreviewed additions, coherent payload changes,
stale proposals, wrong/missing pins, explicit withdrawal and preservation
of prior receipts. Live launcher/verifier preflights require the separately
reviewed receipt; non-live environment isolation removes both bindings.
Fresh exact CI is required. No real source receipt has been prepared,
reviewed or activated during this run; tests use synthetic material only.

The digest pin is an independent operator-controlled configuration trust
anchor, not a digital signature, tamper-proof audit service or verified
human identity. Someone able to replace trusted configuration and files
could select a different receipt. There is no automatic anti-rollback,
third-party document authentication, complete retraction monitoring or
atomic cross-store snapshot. The operator must safeguard the file and
pin and assess the change list, including legitimate withdrawals. Inventory
scans are bounded but actual hosted performance remains unmeasured.
No source-rights, medical-accuracy or clinical-readiness claim. The
existing catalog remains bounded CDC; extending independently reviewable
metadata/source rights to authorized genomic/ClinVar/trial/gene therapy
material remains a separate task. No protected merge, deployment,
billing, Apple purchases, real patients, external provider calls, or
Claude review.
