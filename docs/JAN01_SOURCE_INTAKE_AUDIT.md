# Exact individual source-intake audit — January 1, 2027 (Eastern)

## Recovered baseline

Draft PR #45, remote `803f05ab8540cfbd9c3a39251d8cd717589f2a95`,
local `22d08f0ecd9818b23baec028b2074ee35dfa7fc2`, identical tree
`d25b4ed7c5bdbbb504a960c145244330a0aeab3d`. [Run 53230979324](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53230979324)
tested merge ref `fbf660c04b18169d6e5e2e0177705f8094633186` with zero file
differences. All four jobs passed: regression 164843737085 (816 Python, 121
Node, 14 actual Chromium, six mobile-source tests, nine isolated checks and
three documented skips); dependency audit 164843736987; engineering watch
164843736942; actual iOS simulator 164843736666 (31 development and one
consumer-candidate case, zero failures/skips, clipboard verified first
attempt, 17 screenshots, both synthetic HTTPS cleanup records zero active
sessions/provider requests with one expired session retained). These are
software acceptance results, not clinical or physical-device validation.

## Bounded increment

Individual intake previously recorded a generic audit event. Pending source
bytes could be replaced with coherently rehashed version/content/chunks before
a review, or an original discovery snapshot stripped and rehashed as a
manual source. Review receipts and packet-manifest anchors did not pin every
individual original intake.

- New single and packet intake use the existing audit event with
  `evidence_source_intake:v1:<sha256>` resource, binding immutable tenant,
  source ID, URL, version ordinal/hash, excerpt hash, optional discovery
  snapshot hash, creator and creation time. Actor must match the creator.
  Source/chunks/discovery/audit are atomic and pending only. Deduplication
  checks existing header lineage and chunks, without adding another audit.
- Reconcile all tenant source headers and intake audit membership (1,000
  versions/events per tenant; bounded header lengths) before intake, approval,
  and inventory, detecting missing, duplicate, moved, mismatched or orphan
  events. Packet preflight shares membership and a later limit failure rolls
  back earlier items. Matched approved search/citation, terminology and both
  role model evidence paths check the source's original audit alongside its
  independent approval receipt. Ordinary unaffected nonmatching search
  remains separate; pending damage does not remove a healthy prior match.
- Legacy generic intake is explicitly unpinned, not reconstructed on startup.
  Pending legacy approval requires explicit current version/permission
  attestation; existing exact approval receipts remain independently checked.
  New pinned manual-source legacy request shape remains supported. A registry
  source still needs exact excerpt/permission/discovery review; the intake
  audit cannot authorize retrieval or change scope. Details distinguish
  original pinned, unpinned legacy, and damaged current/tenant history.
  Damaged history blocks approval, with safe withdrawal still available;
  withdrawal neither repairs history nor certifies bytes.
- Existing synthetic PubMed genomic medicine, ClinVar HBB and ClinicalTrials
  gene therapy packet test now asserts per-source pins and separate exact
  reviewer approval. A synthetic ClinVar snapshot-stripping test explicitly
  verifies that an originally linked pending version cannot become a manual
  one through coherent rehashing alone.

The audit shares SQLite's trust boundary with the local source. Coordinated
rewrites, downgrade of an audit marker to a legacy marker, or erasure of
both source and audit cannot be independently authenticated here. Legacy
history is not original-byte proof. No maximum-size production load
assessment, independent external identity proof, source rights verification,
clinical relevance, efficacy, eligibility, safety or specialty competence
is asserted. Inconsistent history remains blocked for intake/approval and
coverage; repair or archival policy requires independent review.

## Software verification

Eight new synthetic API/lineage/role cases; one frontend controller case;
existing mixed-registry API checks and actual browser source detail journey
extended. Focused synthetic review, packet, excerpt, historical ClinVar,
inventory, session, terminology, monitoring and quarantine regression ran
90 cases before the last two new cases; all passed. All 122 Node tests passed.
Ledger and acceptance checks report 1,169 current requirements; founder
audit strict completion exits 2 as expected. Fresh full exact CI required.

No source network/provider request, patient data, proprietary Beam material,
Claude review, live deployment, billing, Apple purchase, protected merge or
clinical-validation claim. No canonical requirement status promoted.
