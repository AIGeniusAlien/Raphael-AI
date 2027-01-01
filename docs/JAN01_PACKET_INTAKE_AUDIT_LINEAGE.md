# Exact packet intake audit lineage — 2027-01-01

## Recovered base
Latest observed open draft PR #42, `feature/referral-documentation-20270101`,
remote `94ed1d6e42cf7c6463ae93de0ab8bd2c82a75acf`, local archive
`acdd6aab361fc7f37fffcc0bff5d71c4c466fecf`, matched source tree
`c6a2758f6ccbc52d7946369bf0834ef1e4ed05d0`. [Exact CI 53190385844](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53190385844)
checked GitHub's PR merge commit `859b2c33d28533a9b8abbbe7bdc2c0a607c88d9b`;
compare with the branch head showed no changed files. All four jobs succeeded:
796 Python, 119 Node, 14 actual Chromium, six mobile-source, nine isolated
checks passed (three separately identified skips), scoped dependency audit
(no known vulnerabilities reported) and engineering watch. Native job
164714157063 passed 31 development plus one consumer-candidate simulator
case, zero failures/skips; independent clipboard probe verified at attempt
one and both synthetic HTTPS cleanups had zero active sessions and provider
requests. PR #41's previously pending native job also completed successfully.
None of these results establishes independent clinical or physical-device
acceptance.

## Gap and implementation
The source-packet manifest originally stored its ordered source versions and
hash in the same row; a coherent same-tenant rewrite of the row and hash, or
deletion of the row, could escape the paginated history checks. The intake
audit only recorded an ID, not the exact hash.

- Every new packet records its canonical SHA-256 in the separate, existing
  `dev_audit` intake event, with the original event name and numeric resource
  ID preserved. The resource type is now
  `evidence_source_packet:sha256:<digest>` for new intake events. No excerpt,
  license, patient information, discovery receipt or token is copied into audit.
  The anchor is committed in the same transaction as the original pending-only
  manifest and source changes; failures still roll back the entire packet.
- Tenant packet POST/history list/detail reconcile all lightweight packet
  headers with corresponding intake audit rows before staging or returning
  history. Missing, duplicate, mismatched actor/digest or orphaned records
  fail closed with a generic 409. A current page still verifies its canonical
  manifests; detail still verifies exact source/chunk and snapshot lineage.
  Intact tenants are isolated. Individual source review/retrieval and safe
  withdrawal do not infer eligibility or denial from an intake packet.
- History reads and staging are bounded to 1,000 headers and audit events per
  tenant, with an indexed audit lookup and length-constrained digest columns.
  At the limit, reads remain available and new packets are blocked without
  writes; no automatic pruning. This is a deliberate synthetic development
  limit, not an accepted high-volume production storage design.
- Older packet audits with the original resource type remain historical,
  explicitly marked `legacy_manifest_unpinned` when the membership and
  original canonical manifest checks pass. No startup backfill or invented
  historical digest. New exact audit records report
  `exact_intake_audit_recorded`; web list and detail show the distinction and
  reject a mismatched status. New intake response must carry exact audit status.
- Tests exercise valid rehashed same-tenant member order, deleted packets and
  anchors, duplicate/moved actor, legacy and restart behavior, tenant isolation,
  packet limit, individual approval preservation, existing mixed registry
  pending/review gates and UI mismatch. Actual Chromium packet history journey
  additionally checks the new status and label.

## Limitations
The separate audit row remains inside the same SQLite trust boundary. This
does not detect a coordinated privileged rewrite/deletion of all copies,
including changes masquerading as legacy history, nor verify original source
rights or medical correctness. Existing old packet digests cannot be recovered
independently. Only the requested page/detail verifies full serialized
manifests, not the entire corpus per operation. No live provider, PHI,
proprietary Beam content, deployment, billing, purchases, protected merge or
Claude review. No requirement state promoted: 1,169 canonical IDs unchanged
(872 partial, 189 missing, 86 verified, 22 implemented-unverified). The founder
completion gate remains exit 2; source authorization, medical coverage and
independent clinical/regulatory evaluation remain open.

## Candidate verification
Local focus: 24 packet/manifest/intake/API methods passed (five newly added
methods), including real isolated synthetic SQLite integration; 24 related
knowledge/discovery/review receipt API methods also passed. SQLAlchemy 2.1.10
was recovered locally; this is not the CI-pinned 2.0.35 environment. Complete
Node: 120/120; standalone frontend: 4/4; compilation, whitespace, canonical
ledger/platform acceptance and read-only founder audit passed. Both portal
and terms Chromium attempts were blocked at application startup by absent
OpenAI SDK (the terms cleanup also reported ProcessLookupError after the
failed server startup). Fresh dependency-equipped Linux and macOS CI is
required. No software result is clinical validation.

Broader local unittest discovery (started before the last bounded-column/UI
and packet-limit-test edits, which were included in the final focused run):
636 test outcomes, 94 errors, two failures and ten skips; not a full pass.
Reviewed the logs: missing OpenAI, Qdrant and pydicom imports, five dependent
`rag.claim_support` patch-target errors, hosted synthetic seeding subprocess
exit 2, and readiness/cleanup errors. Both main server startup failures
explicitly trace to missing OpenAI. No changes to those unrelated modules; no
claim all failures are conclusively environmental until exact locked CI.
All five final added packet unit/API tests passed in the focused run. Mobile
project structural audit and six mobile-source methods passed (an initial
incorrect module selector was corrected to discovery under `mobile/tests`).
No local simulator execution. For next run inspect fresh CI, confirm exact
source tree, triage any genuine regressions, then continue authorized evidence
intake and role-specific workflow acceptance.
