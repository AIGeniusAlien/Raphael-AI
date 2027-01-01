# January 1 — exact historical ClinVar review lineage

Base draft PR #37, remote head `6903ef0d79506b253d2affae90d017ad1a150d12`,
tree `65dcbb788c77ddc0e82c313dced14784095a67a0`. Exact CI
[53153576852](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53153576852)
all four jobs passed: 756 Python, 114 Node, 13 actual Chromium, six mobile
source tests, nine isolated gates; scoped dependency audit (no known
vulnerabilities) and engineering watch; 31 development plus one consumer
candidate native simulator cases, 32/32 and zero failures/skips. Both native
backend cleanup phases reported zero active synthetic sessions and zero
provider requests; clipboard probe verified on attempt one; 17 actual
simulator attachments exported. This is synthetic software verification.

## Bounded genomic-medicine gap

The earlier non-downgradable ClinVar version floor queried only reviewed rows
with an inner-joined discovery snapshot. A withdrawn or superseded
version could lose its snapshot or be coherently rewritten without being
included in the floor, even though its exact review receipt remained
recorded. Moving the source URL or removing source/review rows could also
hide historical identity. This is independent of changed-observation
quarantine receipts: an ordinary reviewed enriched version establishes the
floor even without a later observation.

The floor now reconciles tenant-scoped receipt/source/audit membership,
locates canonical identity from independently stored verified approval
payloads, and compares every matching reviewed version's immutable metadata,
snapshot digest, reviewer and disposition before including it. Missing
snapshots, moved identity, source/receipt loss with surviving anchors and
coherent metadata rewrites require integrity review. Matching exact reviewed
manual versions have no registry metadata floor; pending/unreviewed manual
withdrawals cannot establish one. Existing candidate approval, citation,
search, terminology, procedure and startup alias reconciliation paths use
this checked floor; safe withdrawal remains available. No new observations
or clinical attestations are manufactured; quarantine receipts remain in
force. Other tenants remain isolated.

Existing never-pinned legacy histories retain their old eligibility policy
only where their recorded approval actor and exact immutable intake payload
still agree. This deliberately permits explicit legacy re-review without
relaxing the separate strict current approved-source retrieval check.
Legacy history cannot be independently reconstructed if all historical
copies were removed or coherently rewritten before upgrade. No automatic
re-review or clinical validity claim.

## Verification and limits

Pure receipt tests and authenticated SQLite synthetic tests exercise closed
receipt lineage, snapshot deletion, coherent rehash, moved historical URL,
lost receipt/source with surviving audit, pending alias block, direct
citation and retrieval, startup rollback, tenant isolation, safe withdrawal,
legacy manual re-review and missing legacy linked snapshot. Fresh exact CI
required. The existing same-database trust boundary and 1,000 version /
32 MiB history bounds remain; performance at limits is unverified.
A writer able to change all independent records or roll back the database
can defeat local checks. Full licensed specialty corpus, source freshness
monitoring, independent rights/clinical/regulatory verification and role
workflow acceptance remain open. No real patient data, live sources,
proprietary Beam material, clinical claim, deployment, billing, protected
merge or Claude review. Canonical requirement states unchanged.
