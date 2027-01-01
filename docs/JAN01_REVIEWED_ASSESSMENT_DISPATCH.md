# January 1 — reviewed structured-assessment dispatch

Base: PR #32, remote commit `27025d216d430399ef14dfdd28cade3640995a93`.
Exact CI run 53132822058 passed regression (689 Python, 113 Node,
13 Chromium, six mobile-source tests, nine isolated checks and three
explicit skips), scoped dependency audit (no known vulnerabilities),
engineering watch and native simulator (31 development plus one consumer
candidate, zero skips; actual WebKit recovery and authenticated identity,
clipboard first attempt, zero active synthetic sessions/provider calls).
Unsigned Release compile run 53132822271 passed. This recovers the prior
failed native handoff; it is not physical-device or distribution approval.

## Bounded gap

Both clinician structured-assessment entrypoints (conversation and
intelligence thread) now bind the actual selected evidence list and
recheck session and scope before retrieval, each draft/critic/revision
dispatch, and return or provisional persistence. Historical clinician
evidence and attachment exclusion are rechecked in the thread route.
SQLite local evidence is checked against current review, version, chunk,
provenance and index lineage in a fresh read snapshot. Final intelligence
persistence uses the same immediate transaction as the eligibility check.
The conversation endpoint does not send or approve the draft. No
transaction remains open across model I/O. Assessment SDK requests have a
30-second timeout and no automatic retries outside these boundaries.
Historical evidence also must match the chosen backend.

Prompt construction takes one bounded whole-excerpt prefix (including
separator, item and metadata budgets) for source-count gate, citation
membership and returned evidence. An omitted excerpt cannot satisfy the
distinct-source gate or be cited. A generator cannot return unbound,
changed or stale evidence. A model critic is a software pipeline step,
not an independent clinician or external Claude review.

## Verification and limitations

Synthetic real SQLite/role tests inject revocation between retrieval,
draft, critic, revision, final check and persistence/return; verify
session revocation, history-only source revocation, exact evidence and no
unauthorized persistence; real SDK mock-HTTP tests check no hidden retry;
prompt budget tests cover omitted citation/source counting. Existing
generator fixtures explicitly bind an empty test evidence list. Fresh
exact CI required; local dependency limitations are reported separately.
A revocation after the last read snapshot but before an external provider
receives traffic cannot retract already-dispatched material. Curated
Qdrant eligibility still relies on its existing separate trust path; this
change does not prove fresh Qdrant review/retraction status or source
clinical quality. Full specialty, role and independent clinical
acceptance, actual authorized provider connectivity and distribution
remain open. No canonical requirement promotion, real patients,
live external sources/providers, proprietary Beam content, protected
merge, deployment, billing, Apple purchases or Claude review.
