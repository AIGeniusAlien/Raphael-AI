# Review-gated evidence source packets — January 1, 2027 (Eastern)

## Recovered exact engineering checkpoint

Draft PR #25 corrected remote head `0d6aaed029757c505e6849a3c2c26f7a66983e90` (local-equivalent tree `3b8d4db3b597258b0235b22d978c4a2fdca50946`) passed [CI 53090625361](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53090625361): regression 164401559405 reported 635 Python, 107 Node, all 13 actual Chromium journeys (including corrected chart revocation), six mobile-source, nine isolated gates passed/three skipped. Dependency audit 164401559700 and engineering-watch 164401559665 succeeded. Native 164401559715: 28 development and one consumer-candidate actual simulator tests, zero failures/skips; independent clipboard probe verified attempt one and cleanup succeeded. No physical-device or clinical validation claim.

## Bounded implementation (MK-012, KNOW-017/018/019/022, KNX-011, JOURNEY-006/013)

Previously each authorized excerpt had to be staged as a separate request. Batch preparation is now possible without turning discovery into clinical evidence or bypassing reviewer, permission, identity, safety-hold or version rules.

- Authenticated clinician-only `POST /api/dev/knowledge/source-packets` accepts one to twelve individually permission-attested existing SourceIn structures, with explicit `confirm_pending_only: true`. Enforce 1,200,000 wire bytes before JSON parsing (including streamed bodies), a 600,000-byte normalized aggregate budget, and one version per exact normalized URL or conservatively recognized direct PMID, ClinVar variation/VCV or NCT identity per packet. No inferred DOI/PMC/publisher/related identities, URL rewriting or external lookup.
- Atomic same-tenant SQLite write transaction: reuse historical single-source version/hash/chunk serialization and receipt-session/URL binding; validate existing deduplicated objects including all chunk lineage. A later mismatched, expired or wrong-session receipt, corrupt identical stored version, or end-of-transaction session expiry aborts all packet writes and intake audit events. Keep exact historical versions and statuses; no auto-approval, FTS indexing, clinical execution or hold override. Every new version requires individual existing source review. A repeat with still-valid receipts deduplicates existing versions, including already approved/revoked versions, without changing them.
- Return ordered per-item IDs/status/version hashes and created/deduplicated counts, no source content, permission declaration or discovery receipt in the packet summary. Validation and integrity conflicts use bounded generic errors, with failing item index where applicable. Prior single-source response contract retained; dedup now refuses corrupt stored source/chunk lineage rather than returning it as a successful repeat.
- Knowledge workspace supports an in-memory queue of separately permission-attested manual or discovery-linked excerpts, inspection of exact queued text and permission, removal, explicit pending-only confirmation, atomic save, and links to individual source review. Queue is not persisted in browser storage, receipts are never rendered, and access loss clears the queue. A failed packet keeps the local queue for correction/retry except access loss. Receipt-expired entries must be removed and rediscovered/rebound. No upload or external scraping.

Example (synthetic fixture only):

```json
{"confirm_pending_only":true,"sources":[
 {"title":"Synthetic sample","url":"https://example.org/synthetic",
  "content":"Nonclinical synthetic calibration text.",
  "license_declaration":"Test-owned synthetic fixture only.",
  "permission_attested":true,"org":"Synthetic fixture"}
]}
```

Optional `discovery_receipt` is a current, server-issued, same-session exact-URL receipt; never persist or transfer it. Source-level field validation remains the same as the individual intake endpoint. This is bounded local ingestion, not comprehensive authorized-source acquisition, automated licensing verification, independent clinical content validation, or clinical specialty coverage.

## Verification

55 focused pure Python checks (3 new), 24 knowledge-controller tests (2 new), all 109 tracked Node and four required legacy frontend cases passed locally. Eight new authenticated SQLite API cases cover pending-only retry/dedup, mixed PubMed/ClinVar/NCT receipt-linked scopes, late rollback including audit/chunks, duplicate and aggregate/transport bounds, malformed payload redaction, role/session/tenant isolation, late session expiry and corrupt duplicate refusal. Actual Chromium terms journey extended to stage two local sources after explicit confirmation, verify no preapproval retrieval, individually approve one and confirm only its evidence becomes retrievable. Local SQLAlchemy is missing; integrated API/browser cases require fresh exact-head CI. Full local discovery environment-constrained; exact archive results recorded on draft PR. All 1,169 canonical IDs/states remain unchanged. Unrelated local referral/intelligence work preserved and excluded. No proprietary Beam material, real patient data, clinical claims, external registry call, source content acquisition, deployment, purchase, billing, protected merge or Claude invocation.
