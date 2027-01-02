# January 2 — receipt-bound evidence review presentation

Scope: MK-012, KNOW-017, KNOW-019, KNOW-022, KNOW-023. PR #58's initial review-scope metadata could report an exact review based only on the stored approved flag and the presence of a discovery snapshot.

The current review-scope response now requires the exact review receipt, its original versioned audit anchor and reproducible excerpt/version digests before reporting an attestation. Missing or damaged receipts report integrity review required; unpinned legacy records report explicit review required. Revoked and superseded sources are not represented as pending or currently reviewed. Existing retrieval and withdrawal controls are unchanged. This is local review-record presentation, not an assertion of retrieval eligibility, clinical accuracy, independent rights verification or authorization to deploy.

Synthetic API regressions cover positive linked review, deleted receipt, legacy audit marker, list/detail consistency and revocation. Initial focused suite: 42 passing tests across knowledge, review receipts, topic inventory and lifecycle audit. Fresh exact-source regression and native CI are required; canonical acceptance states remain unchanged.
