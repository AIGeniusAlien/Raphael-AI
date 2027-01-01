# Reviewed excerpt integrity — December 31, 2026 (Eastern)

## Recovered baseline

Draft PR #23 exact remote commit `b85c6f89698c218fb260be31666b9b1f1f6be50e` (local-equivalent tree `77652980768f9e74058231490a6931c744004600`) completed [CI 53077337526](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53077337526). Regression: 618 Python, 106 Node, 13 Chromium, six mobile-source cases; nine isolated gates passed, three skipped. Dependency-audit and engineering-watch passed; no known vulnerabilities within the scanned dependency scope. Native job 164358697368 passed: 28 development and one consumer-candidate actual simulator cases, zero failures/skips, independent synthetic clipboard probe verified on attempt one; cleanup gate succeeded. This is not physical-device acceptance or clinical validation.

## Gap and implementation (KNOW-017/021/022, MK-010)

SQLite approved retrieval and citation resolution previously returned stored chunk text and recorded hashes without recomputing their relationship to the reviewed excerpt. An accidentally altered body, source metadata, missing discovery link or mismatched index could therefore be returned with a stale identity.

- Centralize the existing exact intake version serialization, normalized overlapping chunk algorithm and tenant-scoped chunk identifier; preserve historical manual and discovery-linked digests (including Unicode serialization).
- Before indexing an approved version, verify stored excerpt content, rights attestation, exact metadata/snapshot-bound version hash, and all persisted chunks against the deterministic expected set. Reject mismatch before superseding or changing an existing approved source.
- Before returning any selected lexical match, validate immutable source and selected chunk lineage; reject mismatched FTS title/body rather than sending altered or irrelevant content into clinician, patient or model retrieval. Verify a directly requested approved citation in the same SQLite transaction as resolution and audit. No source excerpt or sensitive details in integrity errors.
- A missing discovery row cannot silently turn a previously linked version into manual approval. Ordinary explicit withdrawal remains available even when integrity fails; no automatic repair, source ingestion or external source request. Explicit review of an otherwise intact source can reconstruct its local FTS index.

This is a local consistency check, not cryptographic authentication against a privileged actor able to rewrite all hashes, completeness checking of all unselected FTS entries, independent licensing or clinical factuality verification. Qdrant and live provider acceptance are separate. No clinical claims, real patient data or proprietary Beam material.

## Verification

49 focused local pure Python checks passed (three new, including historical manual/linked hashes, Unicode, body/metadata/receipt mutations and chunk identity). Five new authenticated SQLite cases cover rollback with missing chunks, corrupted chunks and model retrieval, FTS drift/review, removed discovery linkage and rehashed body/tenant isolation. Local imports blocked by missing SQLAlchemy; fresh integrated CI required. 106 tracked Node and four required legacy frontend cases passed. Ledger/platform acceptance checks and founder audit preserve all 1,169 canonical requirements and states. Local full Python discovery is dependency-constrained; see the draft PR for exact clean-candidate tally and failure classes. Unrelated uncommitted referral/intelligence work is excluded from publication. No Claude review invoked, no protected merge, deployment, billing, purchase or external action.

Next: verify exact-candidate integrated regression and native jobs, then extend authorized review-gated source intake and specialty evidence.
