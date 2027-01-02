# Exact terminology review lineage — January 1, 2027 (Eastern)

## Recovered baseline

Latest draft PR #44 remote `2d7488766324d78d924ea42c188407c73a41c81a`,
local `83a1464aa12579bfeedbb6e8fed97ebe4b459298`, exact tree
`9687eb6b70b4e14fcc4f31c826804ff6dfaabbdc`. [Run 53224040661](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53224040661)
checked merge ref `b7a8cb395e79220acb5ed3bbf6a8c8fdd3c4e5a9` with zero changed
files. All four jobs succeeded: regression 164821270363 reported 809 Python,
120 Node, 14 actual Chromium, six mobile-source tests, nine isolated gates
passed and three documented skips. Dependency-audit 164821270166 found no
broken installed requirements or known vulnerabilities in its scoped
pip-audit; CPU advisory status no_public_advisories. Engineering-watch
164821270459 passed. Actual iOS simulator 164821270593 reported 31 development
and one consumer-candidate case (32 passed, zero failed/skipped), clipboard
verified first attempt, both synthetic HTTPS backend cleanups recorded zero
active sessions/provider requests, and 17 actual screenshot attachments.
One expired session retained in each cleanup by design. This is software
acceptance only; no physical-device or clinical validation.

## Bounded increment

The previous local terminology protection reconstructed the mapping checksum
and checked the current bound source. A coherent alias rehash, however,
could replace the meaning of a reviewed mapping without a new exact review;
a pending row promoted directly to reviewed could also be treated as active.
Neither a self-consistent payload nor an approved source establishes who
reviewed the exact vocabulary mapping.

- The existing review event now records a separate versioned
  `medical_term_review:v1:<sha256>` audit resource, binding tenant, term ID,
  source ID/version, mapping content hash, original creator/time and exact
  reviewer/time. Review and audit are committed inside the same exact-session
  transaction. The reviewer identity must agree with the audit actor.
- Reconcile bounded tenant membership before opt-in alias retrieval or
  coverage and before new mapping approval: maximum 4,000 total mappings
  and 12,000 review/withdrawal events; existing active/source-text ceilings
  remain. Duplicate/missing/moved review anchors, unrecorded approval,
  erased reviewed rows and attempted resurrection after withdrawal fail closed.
  No partial alias expansion or coverage is returned on integrity failure.
  Ordinary unexpanded search remains separate.
- A coherent old generic review audit is explicitly legacy unpinned,
  not a new review. It cannot supply active aliases until a currently
  authorized clinician explicitly confirms the exact current mapping and
  current bound source. Startup never backfills the previous review digest;
  a new review event preserves the original legacy audit. Reviewed or
  withdrawn exact mappings cannot simply be re-reviewed or reactivated.
- Preserve safe explicit withdrawal even if the historical mapping/review
  is damaged or the inventory budget is exceeded, retaining mapping bytes
  and original reviewer fields; an exact single withdrawal audit is required
  for idempotent retries. Withdrawal makes the row terminal and ineligible;
  it does not certify or restore prior damaged history. Orphan audit history
  cannot be repaired by withdrawing unrelated rows. Listing and UI separate
  legacy review, exact local audit, and integrity failure. No verified digest or
  clinician-review claim is shown for a corrupt mapping payload.
- Reviewed ClinVar and ClinicalTrials.gov synthetic source fixtures still
  require a separate exact mapping review, current source and citation
  binding. Scope-qualified search still rejects unscoped aliases. Source
  withdrawal disables use. This is local lexical provenance, not genomic
  interpretation, eligibility, gene therapy research validation, ontology
  licensing or comprehensive specialty competence.

Both audit and local mapping share one SQLite trust boundary. Coordinated
rewrites or erasure of both records, external identity verification,
historical audit authentication, end-to-end clinical quality and bounded
maximum-size performance are not independently established. Damaged
history can be safely deactivated, not reconstructed. Physical-device,
regulated and production release gates remain blocked.

## Software verification

Seven new synthetic SQLite methods (one covers both ClinVar and gene-therapy
trial source journeys), including coherent alias rehash, fake reviewed status,
missing/moved/duplicate audit, reviewer metadata corruption, erased mapping,
legacy explicit re-review, terminal revocation, tenant isolation, and budget
abstention; one new frontend controller case. The actual Chromium terminology
journey is extended to simulate the legacy audit shape only in its private
synthetic database and exercise explicit re-review before search. Full exact
CI still required. No provider or registry requests, real patient data,
proprietary Beam material, Claude review, deployment, billing, purchases,
protected branch merge or external delivery.

Fresh local recovery initially lacked SQLAlchemy; restored exact 2.0.35.
Final focused suite: 31/31 passed (seven new methods), Node 121/121 (32
knowledge controller cases; standalone legacy frontend 4/4); compilation,
diff whitespace, ledger, platform acceptance and founder-source checks passed.
1,169 canonical IDs/states unchanged: 872 partial, 189 not implemented,
86 verified and 22 implemented-unverified. Full founder gate exits 2.
Fresh dependency-equipped full local and exact remote checks separately
required; no browser pass is inferred from the Node controller or API cases.
