# Fixed-query and ClinVar enrichment origin lineage — 2027-01-01

## Recovered exact base
PR #40 remote `e9500e71af1474b97f6f7f7c91bf2991de000215`, local
`8256af451cc40fa95695d01910ab766ada20ee5d`, matching tree
`c4b29f9ccc60141323aa56fb02ae31520c51ebd2`.
[CI 53181424087](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53181424087)
all four jobs succeeded. Regression: 779 Python, 114 Node, 13 Chromium,
six mobile-source, nine isolated gates passed and three documented skips.
Scoped dependency audit and engineering watch passed. Actual native job
164685812152 reported 31 development + one consumer-candidate tests, zero
failures/skips, independent clipboard verified attempt one, both HTTPS
backend cleanups zero remaining active synthetic sessions/provider requests,
17 exported PNG attachments. No physical-device or clinical acceptance.

## Bounded candidate
The previous discovery receipt checked provider/topic and metadata fingerprint
but accepted any nonempty query string; ClinVar version enrichment replaced
the initial fixed discovery query with an exact-record ESummary/EFetch query
without retaining the original discovery snapshot. The clinician detail could
mislabel this latter query as the original fixed query.

- All receipt issuance requires a separately supplied expected query. Every
  runtime discovery, candidate enrichment and exact observation route derives
  this from the selected fixed catalog or exact identifier/operation; the
  connector and route share deterministic query builders. Mismatch or attempted
  injection of server-owned receipt fields fails closed before a receipt is
  minted. No caller-supplied query, identity or free-text input is added.
- New ClinVar enrichment receipts bind the exact initial fixed-query snapshot
  and its digest, including original observed metadata, timestamp, provider,
  topic and canonical variation identity. A repeated enrichment retains the
  initial root, not a recursive chain or bearer receipt. The version-confirmed
  snapshot remains the current metadata record; observation-only receipts
  remain non-intake. Exact source matching, chronological order and bounded
  snapshot size are enforced. New root lineage is checked during shared
  stored-provenance validation and included in the existing version digest and
  durable review receipt; no schema or migration of legacy snapshots.
- Clinician source detail distinguishes the initial fixed discovery query/time/
  checksum from the exact version-confirmation query; legacy records show
  only their recorded metadata query. No missing historic origin is invented.

Synthetic tests cover wrong query/mode, server-owned fields, initial and
repeated enrichment, malformed or moved root, stored digest, legacy behavior,
authenticated mismatch rejection and persisted review lineage, and UI distinction.
Tests intentionally mock public transport; no source/content/rights validation,
actual registry query execution, specialty completeness, genomic classification,
trial matching, or clinical validation. The same-database trust boundary remains;
a coordinated privileged rewrite is not independently detectable. New enrichment
may fail if the initial candidate has expired, its query no longer matches the
current catalog, the timestamps are inconsistent, or the combined snapshot
exceeds the existing size limit; repeat discovery rather than invent lineage.

Existing unrelated referral/intelligence working files remain excluded. No
proprietary Beam material, patient records, deployment, billing, protected
merge or Claude review. Canonical requirement states remain unchanged.
