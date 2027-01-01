> Release audit,2026-10-28: [Current source-scoped readiness audit](RC_RELEASE_AUDIT.md). Sections below are historical checkpoints;older "current" or "final" wording is not a release approval.

## Final verified source evidence

Source commit1da515ac57bbdb7f9ce25b9ae9a6644474593979 passed all three GitHub Actions jobs in [run40422980175](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/40422980175). Actual xcresulttool summary:7native tests passed,0failed,0skipped on Xcode16.4/iOS18.5. Final source also passes193Python,26frontend,6Chromium and5mobile source tests plus14deterministic safety protocol cases. Read-origin guards cover all portal reads/uploads without duplicate budget accounting. The final documentation follow-up changes evidence/ledger only. No merge/deployment/signing/clinical approval. Physical device/authenticated native journey and AppStore/production gates remain open.

## Current verified engineering result — 2026-10-26

Final local consolidated verification passes193Python,26frontend,6Chromium and5mobile source tests,plus14deterministic safety protocol cases,project audit and traceability. Actual GitHub Actions run40421429685 passed all three jobs,including Xcode16.4/iOS18.5 native unit/UI tests. The final common Origin/read/upload guard subsequently passed the full local suite;current-head CI is recorded in PRODUCTION_ENGINEERING_RESULTS.json. Native authenticated staging/device/signing,Windows/macOS Python runtime,full account erasure and independent clinical/security/privacy/operational validation remain incomplete. App Store/production clinical release remains NOT SAFE. Read PRODUCTION_ENGINEERING_REPORT.md and AUTOMATED_DEVELOPMENT.md first. Earlier checkpoints below are historical.

Current production-engineering result:192Python,26frontend,6Chromium,5mobile source tests and14protocol cases passed;fresh86package advisory scan0;filtered high-severity/high-confidence source findings0. Native local compilation skipped;remoteCI status and current live complete/blocked outcomes are recorded in PRODUCTION_ENGINEERING_REPORT.md and PRODUCTION_ENGINEERING_RESULTS.json. Earlier results below are historical.

## Current verified recovery result — 2026-10-26

See [recovery implementation report](RECOVERY_IMPLEMENTATION_REPORT.md) for exact owner commands and next actions,and IMPLEMENTATION_REPORT.json/RECOVERY_LIVE_RESULTS.json for current results. Python181/181,frontend26/26,Chromium6/6 and mobileLinux5/5passed. Actual physician AND patient Chromium workflows completed with realOpenAI/Qdrant,384-dimensional text-embedding-3-small,6CDCdocuments/31vectors,repeat0writes,resolving citations,fresh original-source checks and automated support screens passed. Earlier failed screens are retained in RECOVERY_LIVE_ATTEMPTS.json. This does not establish clinical accuracy. Chart grants/revocation,patient AI and account controls are integrated. Account deletion is review-only;iOS source exists but Xcode/device/signing unverified;Android native absent. No staging deployment,AppStore readiness,merge or production-data claim. All1,112prior requirement IDs/descriptions preserved;machine ledger now1,117rows.

Earlier checkpoint text below is historical and may describe resolved infrastructure or feature gaps;use the current report first.

# Actual live medical intelligence integration — current final result

- Opt-in `python -m scripts.verify_live_medical --live`:passed with actualChromium,actualOpenAIhosted embeddings,actualQdrantsimilarity search andactualOpenAIresponse. No provider mocks. Private synthetic accounts and temporarySQLite only. Case intake was patient-authorized with separateAIpermission. No note approval or clinical delivery.
- Actual encoder:text-embedding-3-small,384finite dimensions. OriginalMiniLMload failedOSError;HFmetadata itself nowHTTP200. No claim of a successful local-model download/load.
- Actual collection:raphael_evidence_v1,384cosine.3CDCdocuments,20active/totalvectors. Resumed after managed-cluster400missing-payload-index failure without deleting4alreadywritten vectors;added16,deduplicated4. Repeat wrote0,deduplicated20. Six filtered search results scored approximately0.62–0.68. FreshCDCfetches matched every returned content hash,exact excerpt,title anddate;all generated references resolved to retrieved source IDs. Live missing-evidence search returned0.
- Three early live verification attempts failed citation checks(two malformed-prefix attempts,one invented-reference attempt). One intermediate bare-ID run and the final registered-label run passed. Unknown references remain rejected;registered labels canonicalize only to retrieved immutable IDs. No failed draft was marked approved. Recorded final artifact is LIVE_MEDICAL_WORKFLOW_RESULT.json,not an earlier failed answer. Citation membership/text provenance do not establish every generated medical claim or population applicability.
- Final Python:`python -m unittest discover -s tests -v`:142passed in47.595s,exit0. Includes142actualtestcases:existing startup/restart,SQLitetriggers,tenant/patient/thread denial,consent expiry/revocation,provider failures,citation integrity,source version preservation,real localQdrantwithsynthetic vectors,hosted-response validation,conflicting-evidence prompt context andunknown-label rejection. Earlier final-candidate runs140and141passed before the additional label/model-space regressions;these are historical counts.
- Final frontend:`node --test tests/*.test.cjs`:26passed,0failed,0skipped.
- Regression Chromium:`python -m unittest discover -s e2e -v`:4passed in21.252s. These four preserve explicitly labeled local-provider fixtures;the separate live physician tool above supplies real external integration evidence. Focused recovery20passed in2.209s after reverse encoder-space protection.
- Full regression children exclude actual credential/backend bindings. No new dependencies or fresh dependency-audit claim. Source-key scan,diff check and requirement preservation run before commit. Reusable live startup guidance saved withrequires_publish=true;no configuration application/publication or deployment performed by agent.

# Authenticated service and HTTPS-routing verification — current

- Real OpenAI:bounded authenticated inference returned nonempty content from gpt-4o-mini-2024-07-18;separate actual SSE request returned streamed content. No fixture responses used for either result.
- Real Qdrant:initial standardURL request failed403because pinned SDK selected6333;controlledHTTPS443collection listing passed using the same scoped credential. Target raphael_evidence_v1 is absent. No collection creation/mutation or ingestion occurred.
- Hugging Face metadata andCDCsource fetch:ProxyError. Real offline model lookup:LocalEntryNotFoundError. Actual encoder dimension and live medical search/citation/conversation remain unverified;ingestion this execution0. Expected384dimensions is configuration,not an actual encode result.
- Final Python:`python -m unittest discover -s tests -v`:134passed in43.647s,exit0. Includes actual SDK port regression and3model/schema-mutation-guard regressions. Focused recovery20passed in1.613s. A prior intermediate run had126passes plus1test-module import error caused by a diagnostic-import indentation mistake;corrected before the final134-test pass. No assertions or deadlines were weakened.
- Node:`node --test tests/*.test.cjs`:26passed,0failed,0skipped.
- Actual Chromium:`python -m unittest discover -s e2e -v`:4passed in21.178s,exit0. Existing synthetic consent/handoff/approval/mobile workflows preserved. Browser provider fixtures remain distinct from real authenticated service checks.
- Actual provider bindings excluded from regression child environments;temporary synthetic SQLite only. Network/start guidance saved with huggingface.co and www.cdc.gov requirements,requires_publish=true;no application deployment or environment publication by agent.
- All1109preceding requirement IDs/descriptions retained;1110current IDs. Runtime key-value diff scan and git diff check performed before commit. No dependency changes or fresh audit claim.

# Connected development sprint — current result

- Full Python:`python -m unittest discover -s tests -v`:130passed in47.005s,exit0. Includes11care tests,new-engine/application persistence,AI provenance,source/intake/owner denial,expiry,approval and retrieval-time revocation without initial provider transmission. Existing startup/restart,/healthz,synthetic database/API operations and recovery tests pass.
- Node:`node --test tests/*.test.cjs`:26passed,0failed,0skipped.
- Actual Chromium:`python -m unittest discover -s e2e -v`:4passed in21.309s,exit0. Extended390px care journey now goes through actual SDK SSE against a clearly labeled local nonclinical provider fixture,evidence reload,explicit handoff,clinician edits,versioned save/approval,patient summary/follow-up,provenance and revocation. No external medical model,microphone,physical mobile or real facility transmission is represented by this result.
- Focused care browser:1passed in7.135s before final full suite. Focused care API:10passed in6.843s before adding the11th revocation regression. No failed tests in this sprint;local diagnostic SDK option/context-manager incompatibilities were corrected before recording the final403 diagnosis.
- Real external smoke:`python -m dev_services --live`:exit1. All five runtime variables present;OpenAI401AuthenticationError,Qdrant403UnexpectedResponse. A bounded read-only follow-up classified OpenAI invalid-key indication and generic QdrantForbidden;both HTTPS destination scopes match saved bindings. No further live retry without changed credentials/policy.
- Live ingestion this execution:0. Collection schema/counts,actual embedding model/dimension agreement,genuine medical retrieval/citation examples and real AI care encounter remain unverified. No collection/cluster creation or modification.
- Saved reusable start_skill instructions (requires_publish=true) preserve secure setup and new handoff;no runtime configuration application/publication or deployment occurred. Dependencies unchanged;no fresh dependency-audit claim.
- Complete sprint directive retained;all1106previous requirement IDs/descriptions preserved. Current requirement matrix has1109IDs. Review check and runtime-key-value scan recorded with final commit;no secrets committed.

# Published runtime and startup checkpoint — 2026-10-26

- Full Python rerun:`python -m unittest discover -s tests -v`:126passed in148.809s,exit0. Includes real run_local.sh startup/restart,/healthz,synthetic patient/conversation persistence and service diagnostic regressions.
- Focused latest-source recovery:`python -m unittest discover -s tests -p test_recovery.py -v`:17passed in6.590s. Fresh subprocess imports main,rag.embedder and evidence.ingest without loading SentenceTransformers;all three loaders preserve first-use caching and normalized vectors using explicitly synthetic constructor fixtures.
- Frontend:`node --test tests/*.test.cjs`:26passed,0failed,0skipped.
- Real Chromium:`python -m unittest discover -s e2e -v`:4passed in79.549s. Synthetic patient/clinician sharing,approval,revocation,streaming-provider fixture,imaging,messaging and mobile390px workflows;not real external inference or physical-device validation.
- Earlier full run:123passed,1failed (124total,195.579s),because the real startup child missed45-second readiness. Eager optional embedding imports were deferred. The first import regression then caught an indirect PubMed eager import;after correcting all three loaders,focused and full reruns passed. No tests were disabled or deadlines weakened.
- Live:four required runtime bindings present,QDRANT_API_KEY absent. One bounded real OpenAI inference request returned401AuthenticationError in1.39s;streaming was not attempted. Qdrant requests/mutations/ingestion:0. Actual remote schema/counts/model compatibility unknown. No citation example or live clinical workflow success is claimed.
- The missing Qdrant secret requirement plus existing-cluster destination were saved as configuration metadata only (requires_publish=true). User must securely supply the development key and correct the OpenAI authentication binding,then review/save/publish settings and reconnect runtime before retrying.
- All1104 preceding requirement IDs/descriptions retained;RUNTIME-001/002 added. `git diff --check`passed;runtime API key values absent from tracked diff. No dependency changes or new audit result;no deployment/merge/real patient data.

# Test evidence ledger

Only executed results belong in this file. Developer protocol tests, real local browser tests, external-service validation and independent clinical studies are different evidence classes. All development tests use synthetic data and temporary databases; no production credentials or patient data are needed.

## Previous verified checkpoint

Before the latest platform expansion, the branch recorded:

| Check | Actual historical outcome | Scope and limits |
| --- | --- | --- |
| `python -m unittest discover -s tests -v` | 36 passed | Recovery, portal authorization/session, synthetic persistence, FTS triggers, assessment contract and real main-app HTTP checks |
| `node --test tests/*.test.cjs` | 19 passed | Legacy and portal controller logic, safe literal rendering and stale session/chart/thread response guards |
| `python -m unittest discover -s e2e -v` | 1 passed | Real Chromium with separate patient/clinician contexts, internal messaging, note approval visibility, mobile layout and logout |
| Dependency compatibility | 74 packages compatible | Runtime plus optional Playwright tooling; no package verification bypass |

These counts are a baseline, not a claim that the latest added modules have passed a final integrated run.

## Current expansion validation

The current implementation adds account administration/throttling/migration, structured charts, secure document sharing, messaging review/status workflows, synthetic DICOM preview, sandbox FHIR adapters and runtime/operations work. Results below must be updated from the actual final runner output. The exact integrated outcome is pending while implementation agents finish their modules.

| Target | Required meaningful evidence | Current result |
| --- | --- | --- |
| `tests/test_dev_admin.py` | Scoped org-admin management, no admin chart privilege, disable/session revocation, self/final-admin protection, migration preservation, login throttling and expiry | 11 passed in the agent’s isolated run (2.936s); existing 14 portal tests also passed (5.450s). Final integrated run remains separate. |
| `tests/test_dev_chart.py` | Typed chart/encounter entries, lab trends/ranges, draft publication, document authorization and bounded PDF/text handling, privacy/consent and persistence | 11 passed in the agent’s isolated run (5.504s); JavaScript syntax check passed. Real-browser/main-app validation remains separate. |
| `tests/test_dev_messaging.py` | Authorized inbox/receipts/attachments, manual drafts and explicit approval/send, at-most-once concurrency and no external delivery | Not yet recorded in this ledger |
| `tests/test_dev_imaging.py` | Actual valid synthetic DICOM metadata/pixels, bounded decoding, authorized image download/report publication, invalid/compressed/oversized inputs | 10 passed in the agent’s isolated run (2.408s), including atomic duplicate handling. No diagnostic model tested. |
| `tests/test_fhir_sandbox.py` | Configured destination validation, synthetic FHIR resources/provenance, failure handling and actual local HTTP fixture | 6 passed in the agent’s isolated run (0.719s), including actual local HTTP fixture and traversal/resource-reference denial. No external sandbox tested. |
| Runtime/operations and full legacy suite | Real normal startup, extension installation, readiness reporting, repeat migration/persistence and compatibility regressions | Not yet recorded in this ledger |
| Integrated browser scenarios | Actual new UI flows, role permissions, errors and no fabricated service success | Not yet recorded in this ledger |

## Service and clinical exclusions

- OpenAI SDK mock HTTP is not a real development inference request. No dedicated LLM credential has been supplied through this task.
- Local Qdrant memory with synthetic embeddings/PubMed fixtures does not validate an external Qdrant server, real model cache, licensed corpus or source-supporting citations.
- A synthetic DICOM PNG preview is pixel viewing, not diagnostic image interpretation or validation of an imaging model.
- A local FHIR HTTP fixture or mock transport is not a live external SMART/EHR service, authorization flow or production writeback.
- Deterministic transcript notes are not AI summaries. Internal stored/read status is not provider-confirmed email/SMS/EHR delivery.
- Clinical diagnostic accuracy, medication safety, transcription quality, subgroup/bias analysis, regulatory compliance and independent clinical/security validation have not been established by developer tests.

Failed, skipped, unrun and blocked outcomes must remain distinct. Do not replace the final run with a zero-test success or assume a PID/open port proves readiness.


## Current execution evidence and limits

95 Python backend/integration tests passed in57.106s.19 Node controller tests passed. The expanded browser run initially failed on an obsolete error-message assertion and Playwright string evaluation prohibited by CSP; assertions were corrected without weakening CSP and rerun results are recorded below. CI workflow `.github/workflows/development.yml` was added but has not run on GitHub. `run_staging.sh` and Render blueprint are prepared, not deployed; automatic Render deployment is disabled. `/readyz` checks development database/schema readiness, not clinical release readiness.

Actual dependency audit found reported advisories in ecdsa,filelock,pillow,pydicom,pypdf,python-dotenv,python-jose,python-multipart,sentence-transformers,setuptools,starlette and transformers. Dependency remediation and rerunning file/model security regressions are release blockers; no clean vulnerability scan or public-deployment readiness is claimed. Full local audit artifact: /workspace/.raphael/vulnerability-audit.json. Existing component tests pass but do not negate these advisories.

New modules:dev_chart.py,dev_messaging.py,dev_imaging.py,dev_knowledge.py,dev_runtime.py and integrations/fhir/sandbox.py. Local evidence is genuinely indexed SQLiteFTS5 over manually supplied reviewed excerpts; it is not independently verified medical evidence or embeddings. Live OpenAI/Qdrant/FHIR, voice,postgres migrations, full roles,caregiver,external clinical messaging and clinical validation remain incomplete.

Final corrected Chromium run:2 tests passed in29.088s. Expanded platform scenario covers internal draft/edit/approval/send, administration and actual DICOM preview/report review; the preserved original portal scenario also passed. No external clinical service was validated.


## Dependency remediation superseding earlier audit blockers
See SECURITY_REMEDIATION.md for pinned upgrades,JWT regression coverage and current audit results.97 full Python tests and2 real Chromium scenarios passed on the upgraded runtime. Historical earlier dependency findings above describe the pre-upgrade build; they are not the current package state. Other deployment and clinical validation gates remain open.


## Core intelligence implementation checkpoint

Full Python discovery:108 tests passed in79.334s,including9 new streaming/documentation contract tests. Frontend discovery:26 tests passed,including7 voice-controller fixtures (consent,denial,standard/handsfree,wakephrase,timeout,late permission and retired callback guards). Initial Chromium3-scenario run passed in48.068s; after adding a delayed-response regression,the test interception itself needed correction (unroute had already handled a pending route). The corrected intelligence scenario passed in15.843s; final combined browser result is recorded below. Cancellation testing found a genuine UI abort-error message overwrite,which was fixed. No assertions or CSP protections were disabled.

The intelligence browser uses a local deterministic HTTP streaming fixture through the actual OpenAI SDK and real SQLite knowledge retrieval. It does not demonstrate live medical inference. It demonstrates received stream deltas,cancellation,stored citation links,patient context,encounter consent,incremental transcript templates,editing,explicit approval,audit,reload and stale-response protection. Voice tests are fixtures,not real microphone/speech-vendor evaluation. No dependency versions changed; the prior clean vulnerability snapshot is retained.


## Final core intelligence release evidence

Final complete Python discovery:109 tests passed in69.126s. Final Node discovery:26 tests passed. Final complete Chromium discovery:3 scenarios passed in48.338s on the frozen source,including the new local HTTP streaming fixture and retired-session response regression. No tests skipped or expected failures substituted. Dependency compatibility remains clean for86 installed distributions; no new dependency was added and the prior zero-known-advisory snapshot remains the dependency baseline. Requirement preservation check:all872 earlier IDs/descriptions retained,879 total after CORE-001–007.

No real LLM credentials or Qdrant URL were present. Real microphone/speech-vendor accuracy was not tested. Browser speech controller tests use fixtures; documentation templates are deterministic,not AI clinical note generation. Clinical chat attachments,OpenAI realtime audio/diarization,AI note synthesis and independent clinical validation remain incomplete. No merge,deployment,real patient data or external clinical communications.


## Combined master/principal directives: verified care checkpoint

Final Python discovery:119 passed in71.957s. Focused care tests include7 cases:patient report/source preservation,receiver-only sharing,expiration/revocation,summary version approval,unauthorized patient/clinician/tenant/admin denial,separate AI consent and suppression of later tokens after mid-stream revocation. Three diagnostics tests verify missing runtime bindings,zero default network requests and secret-safe errors. Node discovery:26 passed. Earlier complete Chromium discovery:4 passed in63.095s;final frozen-source browser results are recorded below. The care scenario runs at390px and covers reported history/contacts,source-marked emergency view,draft snapshot,explicit grant,receiver review,unsaved-summary approval rejection,versioned approval,patient summary,AI snapshot navigation,revocation and unauthorized access. It uses no external clinical provider or facility.

First care browser attempt failed because its synthetic medication/allergy fixture omitted required dose/reaction fields. The fixture was corrected to match existing validation;no validation was weakened. All879 prior requirement IDs/descriptions are preserved;1104 total after additive combined-mission rows. Dependency compatibility passed for86 installed packages;no dependency or prior security remediation was changed. The prior vulnerability snapshot remains historical,not a new scan result.

Live service evidence is in LIVE_INTEGRATION_RESULT.json:all five required variables were absent from the attached machine;no inference/authenticated retrieval/corpus ingestion was performed. Expected collection/default vector metadata is not actual remote evidence. PWA metadata/mobile viewport tests do not demonstrate physical iPhone/native/App Store installation,microphone services or biometric/push support. No production data,external clinical message,merge or deployment.


## Final combined-directive results

119 Python tests passed in70.907s on the final backend including sanitized Qdrant startup warnings;26 Node tests passed;4 real Chromium scenarios passed in63.578s,including the complete390px patient/receiver journey. The earlier118-test checkpoint preceded the added mid-stream consent-revocation regression. All879 earlier requirement IDs/descriptions remain unchanged;1104 total IDs now include225 additive mission/acceptance entries. All dependency compatibility checks passed for86 installed packages;the dependency lock and prior remediation were preserved.

OpenAI:blocked before authentication because runtime LLM_API_KEY/LLM_BASE_URL/LLM_MODEL were absent. Qdrant:blocked before authentication because runtime QDRANT_URL/QDRANT_API_KEY were absent. No collection was created,recreated or populated;actual remote collection schema,point/document counts,retrieval and citations remain unverified. Default collection raphael_evidence_v1 and384-dimensional MiniLM configuration are code expectations only,not observed remote facts. No keys or raw provider exceptions were exposed.

Working internal care workflow is not live hospital connectivity,global chart-consent replacement,clinical validation,native iOS distribution or a hosted preview. No merge/deployment,real patient records,external clinical messages or live billing. See CARE_JOURNEY.md,INFRASTRUCTURE_STATUS.md and MOBILE_ADR.md for exact operation and blockers.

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

> 2027-01-01 exact local source review receipt candidate (KNOW-017/019/021/022/023/026, MK-001/002/010/012, CORE-006, CI-008): [separate exact review record, audit anchor and lifecycle eligibility across local genomic/registry and manual evidence](JAN01_LOCAL_EVIDENCE_REVIEW_RECEIPTS.md). PR #35 exact CI passed 736 Python, 113 Node, 13 Chromium, six mobile-source, 32 native simulator cases, scoped dependency audit and engineering watch. Fresh candidate CI required; no clinical validation or canonical requirement promotion.

> 2027-01-01 confirmed quarantine receipt candidate (KNOW-017/019/021/022/023/026, MK-001/002/010/012, CORE-006, CI-008): [exact changed-observation and quarantine audit history, fail-closed eligibility and legacy reconciliation](JAN01_QUARANTINE_EVIDENCE_RECEIPTS.md). PR #36 exact regression passed 746 Python, 114 Node, 13 Chromium, six mobile-source, nine supported gates, dependency audit and engineering watch; native was running at preparation. Fresh candidate CI required; no clinical validation or canonical state promotion.

> 2027-01-01 historical ClinVar review lineage candidate (KNOW-017/019/021/022/023/026, MK-001/002/010, CI-008): [exact closed reviewed identity and snapshot history preserves non-downgradable registry version floor](JAN01_CLINVAR_HISTORICAL_REVIEW_LINEAGE.md). PR #37 exact CI passed 756 Python, 114 Node, 13 Chromium, six mobile-source, 32 native simulator tests, dependency audit and engineering watch. Fresh candidate CI required; no clinical validation or canonical requirement promotion.

> 2027-01-01 exact routine monitoring history candidate (KNOW-017/019/021/022/023/026, MK-001/002/010, CI-008): [chronological unchanged observation, audit and receipt integrity without weakening quarantine or safe withdrawal](JAN01_ROUTINE_MONITORING_HISTORY.md). PR #38 exact regression passed 764 Python, 114 Node, 13 Chromium, six mobile-source, audit/watch; native cancelled before recorded steps (PR #37 passed 32 actual native). Fresh candidate CI required; no clinical validation or canonical promotion.
