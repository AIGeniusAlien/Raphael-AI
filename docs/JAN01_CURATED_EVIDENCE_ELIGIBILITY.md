# January 1 — curated Qdrant evidence eligibility

Base PR #33 exact remote head `0bf9a9d3e85a998c11e56a9b8e02a65d55a0a78b`.
Run 53139680347 succeeded: 703 Python, 113 Node, 13 Chromium, six mobile
source tests, nine supported isolated checks (three explicit skips),
scoped dependency audit and engineering-watch; actual iOS simulator
31 development plus one consumer-candidate case, zero failed/skipped.
This recovers the previous pending native result. No clinical validation
or native distribution approval.

## Bound the existing curated catalog trust path

The existing CDC catalog's stored active Qdrant payloads now undergo
read-only bounded inventory, exact embedding schema/tag, catalog/rights/
scope metadata, publication state, complete ordered chunk reconstruction,
whole-document hash, version hash and deterministic chunk/point identity
checks. Withdrawn/retracted flags veto current versions; duplicate,
partial or mixed active versions fail closed. Search cannot expose a
hit whose full payload/point ID differs from its checked inventory.
An unexpected active payload field is rejected, not exposed. Coverage and
direct current citation resolution use the same exact schema gate;
historical stored records remain unchanged. Search preflight does not
embed the query when eligibility is broken.

Current evidence and assistant history are checked against a fresh
read-only Qdrant inventory before clinician/patient conversational
provider dispatch, claim screening and completion, including the
structured assessment draft/critic boundaries and final return/store.
Patient evidence projection is compared exactly against its authorized
public fields. Local session, scope, backend and citation checks remain
independent; no SQLite read/write lock is held across remote checks.
Portal Qdrant assessment selects curated search explicitly, not the
legacy vector path. Legacy non-portal APIs are unchanged.

## Verification and limitations

Tests use actual local Qdrant files, real SQLite role routes and
synthetic vectors/HTML only. Fault injections cover missing, mixed,
corrupt, withdrawn and substituted chunks, exact patient projection,
provider/critic/claim dispatch, an independent SQLite writer during remote
checks, stale historical evidence and final
persistence. Existing mocked protocol tests still explicitly mock
eligibility. Fresh exact CI is required.

The catalog and payload hashes are not externally authenticated source
manifests or clinical review. These checks establish consistency against
the indexed state observed at each read, not a transactional cross-store
snapshot, immutable third-party source proof, independently verified
rights, automatic retraction monitoring or clinical evidence truth.
Concurrent remote writes can occur after a check; earlier transmissions
cannot be retracted. Collection scans are bounded but may be costly;
no live Qdrant connection, embeddings, external corpus or patient data
were used. Existing collections with incomplete/conflicting metadata
require explicit review; do not silently repair them. Authorized specialty/
genomic/ClinVar/trial/gene therapy source review and expansion remain open.
No canonical status promotion, clinical claims, deployment, billing,
Apple purchases, protected merge or Claude review.
