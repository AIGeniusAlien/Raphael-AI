# Reviewed evidence dispatch and historical lineage — 2027-01-01

## Recovered baseline

PR #30, `78e0355ced618e238e15e31a7bc78dd5186dc3e8`, tree
`3540aef4290405875d3eae2a706ece042dc89350`: exact workflow
`53117825729` passed. Regression: 684 Python, 113 Node, 13 Chromium,
six mobile-source checks; nine isolated gates passed, three skipped.
Scoped dependency audit reported no known vulnerabilities; engineering watch
passed. Native job 164486039201: 28 development and one consumer simulator
case passed, independent clipboard attempt one, 17 actual screenshots,
cleanup zero active synthetic sessions/provider requests. Native validation
included authenticated identity re-verification after WebKit termination;
this is not a general stability claim.

## Candidate

KNOW-017/021/023, CI-008, DEF-143, JOURNEY-076: revalidate the actual
tenant-local retrieved chunk against the approved current source, immutable
version and source/chunk digest, indexed content, review identity, recorded
holds and discovery lineage. Do not re-rank or substitute evidence. Apply
the same gate to the evidence snapshots attached to each reused complete
assistant turn (last 20 clinician / 10 patient complete messages), requiring
historical canonical citation membership. No earlier clinical record, source
snapshot, or patient history is rewritten. Patients retain their projected
public evidence fields; clinicians additionally bind exact version and
review metadata. Retrieval-age and rank annotations are historical, not
proof of current eligibility.

Recheck in a read transaction before initial model dispatch and claim-screen
dispatch; recheck and persist completed content in one immediate transaction
before the completion event. No SQLite transaction spans external provider
calls; a source can change after dispatch, and already-transmitted or
provisionally streamed text cannot be recalled. Failure is redacted and
does not emit completion. A withdrawn historical source blocks reuse even
if fresh evidence exists. Unknown/mixed historical backend snapshots fail
closed; streaming backend switches require a new conversation. Identifiable
curated Qdrant history stays on its existing separate trust path, not a
claim of current Qdrant review/revocation verification. Structured assessment
gates captured historical evidence before invocation and persistence; fresh
assessment draft/critic retrieval is not altered by this candidate.
Deterministic safety notices and evidence-free abstention still make no
model request. The existing evidence event is a retrieval-time snapshot,
not the final dispatch authorization.

Synthetic tests exercise real local review sources and role endpoints:
revocation between search and model; withdrawn history with fresh replacement;
unchanged historical records; redacted tampered snapshots; revocation
during generation before claim checker and after checker before completion;
assessment history gate and deterministic patient notices. Existing protocol
tests with fabricated retrieval payloads explicitly mock only the local
source verifier, not the role endpoint. Exact candidate CI required.
No live provider/source access, production deploy, actual patients,
clinical validation, proprietary Beam data, financial actions or protected
branch merge. No founder requirement status promoted.

## Remaining boundaries

Source state may change between the final read and actual external provider
transmission; the service cannot atomically commit with a remote provider.
Do not treat prompt/source integrity or successful citation membership as
medical accuracy. Curated external retrieval and fresh structured-assessment
draft/critic dispatch need their own explicit current-eligibility contracts.
Clinical specialty coverage, licensed approved corpus, independent clinical,
privacy/security, native device and launch validations remain incomplete.


## First CI and correction

Initial candidate `3c0579d75f1834748165efe6c3c32f183f6b90c1`, run
`53126742722`, regression job `164513950151`: 689 Python cases,
one failure in the new search-to-dispatch test; 113 Node, 13 Chromium,
six mobile-source checks and the other isolated gates passed. The failing
fixture patched the module-level retrieval function that otherwise recursively
opens its own read transaction, then inadvertently invoked the patched name
while performing real retrieval. The endpoint correctly refused with 503,
but this did not exercise the intended after-retrieval boundary. The corrected
fixture supplies an explicit read transaction to the original function and
asserts exactly one retrieval, exact retrieved source ID, and zero provider
calls. The other four new integration tests passed. This is not evidence of
a production fault or clinical validation. Fresh exact corrected CI is
required; prior security jobs passed.
