> Historical source-scoped report. For the 2026-11-01 product increment, current test results, live failures, native acceptance and release gates, use [RAPHAEL_FINAL_LAUNCH_READINESS.md](RAPHAEL_FINAL_LAUNCH_READINESS.md). Older wording below is preserved and does not establish current approval.

> Release audit,2026-10-28: [Current source-scoped readiness audit](RC_RELEASE_AUDIT.md). Sections below are historical checkpoints;older "current" or "final" wording is not a release approval.

## Expanded-corpus live conversation acceptance

The first9-document conversation attempt failed strict membership because the model wrote `[E1, 2025-09-23]`. The exact failed draft and original source snapshots are retained in MASTER_EXPANDED_INITIAL_FAILURE.json. No fuzzy citation normalization or relaxed support check was introduced. A single formatting example now places the date outside the brackets;regression still requires combined label/date references to fail before support checking. The next real OpenAI/Qdrant/Chromium physician AND patient workflows completed with exact rendered resolver links,source hashes/excerpts and automated support screens verified. MASTER_EXPANDED_LIVE_RESULTS.json contains the actual outputs. No clinician approval or clinical-validation claim.

Failed generations now persist a bounded failure stage/exception class through additive migration,without provider payloads,credentials or patient content in errors. Provider cleanup happens before completion;its failure cannot send a false completion event. New regressions cover both behaviors. A full206-test run exposed two stale test assumptions (six-source catalog and private single-model cache);the tests now retain their behavioral assertions for the expanded9-source/model-keyed implementation. The25affected tests pass;final full suite pending. Native third attempt failed HTTPS backend readiness before compilation;bounded backend startup diagnostics added for the next real run. All native failures remain preserved.

## Latest checkpoint — expanded development corpus

Three additional reviewed CDC text pages were additively indexed:heart-attack education(adult scope),sepsis education(general scope),and flu signs/warning signs(general scope with age-specific subsections). Actual collection now9active documents/48vectors,384-dimensional text-embedding-3-small. First pass wrote17vectors and deduplicated31;repeat wrote0and deduplicated48. No existing point/version was deleted. Original six-document results below remain historical evidence. The hypertension candidate was excluded because its attributed ACC/AHA table needs separate reuse clarification. Titles,dates,URLs,license policy hash,content/source hashes,population scope and provenance are in MASTER_EVIDENCE_MANIFEST.json;actual counts in MASTER_INGESTION_RESULTS.json. This remains a small educational corpus,not comprehensive clinical knowledge.

Expanded live routing evaluation:8cases passed;7topic queries returned their expected CDC source first;missing evidence0;fresh-source integrity and population filters passed. See MASTER_EXPANDED_RETRIEVAL_RESULTS.json. Scope is elementary source routing,not clinical accuracy. After actual environment reconnection,NCBI public discovery succeeded for PMID39669647,PMCIDPMC11634572,DOI10.7759/cureus.75464. This off-topic top bibliographic match is retained as connectivity evidence only;article full text was not downloaded or indexed and its clinical applicability/reuse is not asserted. Earlier proxy failure remains preserved.

Native rerun40432521695 atdce963f compiled and launched the configured app without the navigation-bar crash;all6unit cases and unconfigured UI passed. The new authenticated case failed at WebKit accessibility field activation before login:actual summary7passed/1failed/0skipped,total8. MASTER_NATIVE_SECOND_FAILURE.json preserves diagnostics. A real swipe/coordinate focus gesture corrects the UI-test hit-point path without bypassing form login. Expanded native readiness and server-session logout assertions await the next actual run;no authenticated native success is claimed yet. Inactive native content is now hidden from accessibility as well as visually covered. Reserved .test service hosts are explicitly rejected for Release packaging.

Latest complete local run205Python/26frontend/6Chromium/5mobile structure tests plus14deterministic safety checks passed. A subsequent model-keyed bounded encoder-cache fix passes the8PubMed safety tests;new source/native source changes still require final CI. Fresh installed-package audit:86packages/0known advisories. Fresh expanded source scan:0high-severity/high-confidence findings and0scan errors. Full-product clinical/security/privacy/identity/erasure and Apple release gates remain open.

# Master engineering increment — 2026-10-26

Continues clean baseline `9feeab359223e06ebb5f448a86529096ac082f4b` on `fix/sqlite-startup-recovery`, preserving draft PR #1. No merge,deployment,real patient data or clinical communication.

## Physician failure and resolution

The saved baseline report contains a single paragraph citing two sources. The checker supplied exact supporting spans for only CDC chunk `a428f827958f1d9c18a3d44bb86cf8c4fa38f9813b98f622275528581dbfbdf2`;the other citation `ba26c47952ae63756396d2a8160a9895122af722c3e6abca92529a5161dfd66c` had no supporting quote. Python correctly changed the proposed verdict to unsupported/missing_support. An additional citation is not additional evidence by itself. This was not an authentication failure or a demonstrated need to reduce thresholds. The old prompt supplied a pair of citation examples,which could encourage padding;that pattern is removed and minimum sufficient,adjacent-claim support is explicit. Provider verdict and exact unsupported citation IDs are now recorded,without relaxing the gate. No automatic retry or deletion of failed evidence.

Actual new authenticated OpenAI/Qdrant/Chromium physician workflow completed;the checker selected exact CDC sentences for the one relevant citation. Patient education also completed. Fresh source hashes,dates and exact excerpts matched CDC originals. See MASTER_LIVE_RESULTS.json. This is automated screening,not clinical validation. Prior blocked reports remain intact.

## Retrieval coverage

Active curated corpus remains six CDC documents and31vectors in `raphael_evidence_v1`,384-dimensional `text-embedding-3-small`,Cosine. This increment performs no collection writes. Actual hosted dimension validation and Qdrant model-space guards run on retrieval. Semantic candidate limit48 and unchanged0.35threshold precede keyword BM25 and reciprocal-rank fusion. Each returned excerpt records semantic rank,lexical rank,matched query terms and fusion score. These scores are not clinical confidence. Population,current-version and embedding-model filters remain. Unsupported/missing-evidence queries abstain.

The clinician stream searches this reviewed curated corpus or the tenant's approved SQLite evidence,depending on explicit configuration. It does not consult PubMed,PMC,WHO,NIH,FDA,DailyMed or licensed proprietary databases during this conversation. Existing `pubmed/` ingestion indexes bibliographic metadata,not licensed full-text guidance;it must not be represented as comprehensive medical knowledge. Broad source discovery,rights review,retraction monitoring,expert evaluation and clinical coverage remain incomplete.

## Documentation

Seven deterministic preparation formats now use the existing consented session and versioned note architecture:SOAP,progress,H&P,consultation,discharge,referral,and after-visit summary. Each generated draft snapshots exact transcript IDs/content/origin/time and authorized chart entries with patient/encounter/time provenance. An additive nullable SQLite column preserves old notes. Edits retain the original snapshot,stale versions fail,approved notes remain immutable,and explicit approval publishes to the patient record. The UI now states publication explicitly and restores the saved document format on resume.

Missing examination findings,diagnoses,hospital course,medication reconciliation,urgency and plans remain explicitly unfilled. Templates do not infer these facts or submit orders,referrals,billing or insurance forms. Full intelligent paperwork automation is not complete. Bounded contexts exceeding20chart entries fail rather than silently omit additional records.

## Verification and outstanding work

First full local pass:197Python,26frontend,6Chromium,5mobile structural tests,project audit,traceability and14deterministic safety protocol cases. The new responsive screenshot pass found real tablet overflow977pxat768px,caused by unwrapped evidence URLs/identifiers. Targeted correction passed actual1440pxdesktop,768pxtablet,390pxmobile and320pxwith20pxtext checks. Screenshots were visually inspected;existing assets/palette/layout remain. Citation actions now have readable spacing and correct hybrid-retrieval resolver routes. Native CI extension uses actual main:app on simulator-trusted ephemeral HTTPS with isolated synthetic accounts;the first helper import-path failure was fixed and real execution is pending. This is a checkpoint,not a complete-release claim.

Baseline native evidence remains7actual Xcode16.4/iOS18.5 tests at baseline source. New authenticated native results must be reported separately. Physical devices,public HTTPS staging,Apple team/bundle/signing,brand icon authority,privacy disclosures,guardian/identity/MFA,erasure/retention,BAAs,independent security/clinical validation and operational controls remain open. No HIPAA/FDA/AppStore approval is claimed.

Demonstration:synthetic development only. Controlled clinical pilot and clinical production:NOT READY. TestFlight:unsigned simulator testing does not produce an installable release;follow mobile/submission instructions only after owner-provided Apple signing and authorized staging prerequisites pass.

## Additional knowledge-pipeline safety and actual retrieval evaluation

The legacy PubMed importer could accept a target collection on name alone. It now checks dimensions,Cosine and every bounded existing payload's embedding model/dimension before discovery or writes. Actual encoded array shape,finite values and nonzero vectors are checked before new collection creation. Clients close in finally. Discovery is bounded to20records,2000query characters,2MBresponses,fixed HTTPS origin/no redirects/retries,and numeric canonical PMIDs. DOI/PMCID metadata is retained where provided. Explicit retracted/retraction/expression-of-concern publication types are excluded;existing matching records are retained but marked inactive. Legacy clinical retrieval excludes metadata-only discovery records and withdrawn content. Full retraction/supersession relationship monitoring remains incomplete. Bibliographic metadata is explicitly not clinical claim-support text;full-text permissions remain unverified. Seven synthetic protocol regressions cover these guards,plus a legacy clinical-retrieval exclusion regression.

One actual read-only NCBI attempt failed ProxyError before metadata results. The current configuration lacks `eutils.ncbi.nlm.nih.gov`;no repeated live retries or PubMed/Qdrant writes were attempted. Using the cloud onboarding skill,saved additive domain requirements for that host and `results-receiver.actions.githubusercontent.com` (native CI log access),preserving the existing full allowlist,and prepended current startup instructions. Draft save confirmed `requires_publish:true`. The owner must review/save/publish the environment configuration and reconnect before rechecking those destinations;the draft is not runtime proof. No new secret values are needed for bounded public PubMed discovery.

Actual read-only five-case retrieval evaluation passed. Four elementary catalog-topic queries (antibiotics,stroke,diabetes,asthma) returned their expected CDC source first;catalog-source recall@6andMRRwere1.0. Missing evidence returned0. Every retrieved excerpt matched freshly fetched source text/hash and population scope. This small routing benchmark is not a clinical accuracy or safety evaluation. Results:MASTER_RETRIEVAL_RESULTS.json.

## Configured native launch failure retained

Actual run40431409326 at3fa993fa06e33264034a42c96889a629e933b2b9 reached the real HTTPS backend and simulator,but configured app launch crashed with NSInternalInconsistencyException in SwiftUI.UIKitNavigationBar:the visible top item belonged to another navigation bar. This prevented both hosted unit execution and authenticated UI login;the unconfigured UI case still passed. Actual xcresult summary reported1passed,2failed,0skipped,total3. It is not an8-test pass. MASTER_NATIVE_INITIAL_FAILURE.json preserves sanitized diagnostics.

The main view does not push SwiftUI destinations;section navigation replaces the same WKWebView. The unnecessary main NavigationStack is replaced with a stable native section header/menu/settings control,retaining the privacy overlay and secure shared web session. The independent settings modal keeps its own stack. Actual remote rerun is required before calling this resolved.

## 2027-01-01 reviewed structured-assessment dispatch candidate

See [bounded dispatch and exact evidence lineage](JAN01_REVIEWED_ASSESSMENT_DISPATCH.md).
Recovered PR #32 exact regression, scoped dependency audit, engineering
watch, 32 native simulator cases and unsigned Release compile passed.
Candidate requires fresh exact CI; no canonical acceptance promotion or
clinical validation. Curated Qdrant eligibility remains a separate gap.

## 2027-01-01 curated Qdrant eligibility candidate

See [curated inventory and dispatch eligibility](JAN01_CURATED_EVIDENCE_ELIGIBILITY.md).
PR #33 exact CI passed 703 Python, 113 Node, 13 Chromium, six mobile-source,
32 actual native simulator cases, dependency audit and engineering watch.
Fresh candidate CI required; no clinical validation or canonical promotion.

## 2027-01-01 separately pinned curated source manifest candidate

See [review receipt and explicit activation protocol](JAN01_CURATED_SOURCE_MANIFEST.md).
PR #34 exact CI passed 722 Python, 113 Node, 13 Chromium, six mobile-source,
32 actual simulator cases, scoped dependency audit and engineering watch.
This candidate requires fresh CI and operator provisioning of a separate
reviewed receipt/pin before curated Qdrant use. No canonical requirement
promotion, external source authentication, clinical or release validation.
