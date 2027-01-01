# January 1 — durable confirmed evidence quarantine history

Base: draft PR #36, head `4737fe752c369ff176da6b753e20d361cc686576`, tree
`2f58c2a664ebff80597751abaf9036f5e99b40ab`. Exact regression run
[53151297973](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53151297973):
746 Python, 114 Node, 13 Chromium, six mobile-source and nine supported
isolated gates passed; scoped dependency audit and engineering watch passed.
Native job was still in progress when this candidate was prepared.

## Bounded medical-brain gap

The approved-source receipt preserves the reviewed version, but a confirmed
changed-metadata observation could previously disappear or be coherently
rewritten. This could silently relax a recognized PMID hold, ClinVar version
quarantine or ClinicalTrials.gov identity quarantine despite the preceding
clinician decision. Every confirmed changed-metadata observation now records
a separately hashed canonical local receipt and distinct receipt audit marker
in the same transaction as the observation, withdrawal and alias handling.
It binds the source and observation IDs, tenant, exact URL/version, original
and observed snapshot digests, exact prior approval digest, reviewer and
recorder accounts/timestamps and original quarantine audit identity.
No body text, patient data, discovery bearer token or new clinical claim is
stored in the receipt.

Tenant-scoped membership must agree between the changed observation, its
original audit anchor, receipt and receipt marker. Exact content, identities,
prior approval and outcome are verified; missing, duplicate, rehashed or
inconsistent history fails closed before retrieval, current citations,
coverage, approval, exact registry checks, observation retries and concern
review, including role evidence boundaries and terminology/procedure lineage.
An integrity incident is a 409, not a successful empty evidence result.
Routine unchanged observations retain existing behavior. Withdrawal remains
available, but does not erase the recorded integrity incident.

## Migration and limits

The first additive schema installation reconciles legacy changed observations
only when the corresponding historical quarantine audit event, identities,
snapshot fingerprints and recorded source approval agree. It marks these
receipts `legacy_audit_reconciled` and writes a separate actor-null migration
audit event, never a new human attestation. Existing receipt markers prohibit
silent reconstitution after table loss. The transaction rolls back on
contradiction. Legacy receipts cannot prove the pre-migration historical
bytes independently; the migration records the existing coherent history.

Bounds: 1,000 changed observations/receipt anchors per tenant, 32 MiB total
snapshot history, 32 KiB per snapshot and 16,000 canonical receipt bytes.
The same SQLite trust boundary remains: this is not a signature, external
append-only ledger, anti-rollback or protection against a writer who alters
every copy. Performance at the limits is not validated. It does not create
a hold-clearance path or make clinical assertions. Independent source rights,
authorized full specialty ingestion, current clinical guidelines, genomic
interpretation, trial and gene-therapy professional review, clinical
benchmarking and production controls remain unverified. No proprietary Beam
material, live source/provider calls, patient data, deployment, billing,
protected merges or Claude review. Canonical requirement states unchanged.

Synthetic tests cover exact receipt/marker membership, coherent rehash,
source/actor lineage, migration, PubMed alias retention, ClinVar version
floor, trial alias and healthy citation fail-closed, tenant isolation, and
withdrawal. Fresh exact CI required.
