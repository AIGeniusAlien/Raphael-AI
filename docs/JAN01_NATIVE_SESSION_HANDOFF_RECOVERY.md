# Native sign-in compensation and bounded private WebKit handoff — 2027-01-01

## Recovered baseline and real failure

PR #31 corrected head `a668ef71f392173cf7fa2d17f98823727e8fb425`,
tree `93834143a38afa1eb9502901b34819aa9e03efbc`, run
`53127870130`: dependency-equipped regression 689 Python, 113 Node,
13 actual Chromium and six mobile-source checks passed; dependency audit
and engineering watch passed. Native job 164517804020 failed (26/28
development cases passed; 2 cases failed; no skips; the consumer candidate
did not run). XCTest reported three issues within two failed cases.
The typed actual HTTPS patient/clinician sign-in case reported error -1001
(timeout). The MFA foreground case reached the interruption/recovery UI,
but did not show authenticated web identity after the retry. Cleanup
reported an active synthetic server session and failed. The overall workflow
failed. Earlier PR #30 native 29/29 success remains historical, not
acceptance for PR #31. Neither the exact cause of the network timeout nor
the cause of actual simulator WebKit process interruption was established.

## Bounded engineering change

COMPLETE-001 / PLATFORM-006: a successful login POST can issue a scoped
session cookie followed by a failed identity decode, verification request,
or private browser handoff. Capture that exact valid cookie before decoding
the returned identity; when a subsequent stage fails, hide/discard the
private workspace and issue one bounded logout against that same session.
Do not replay credentials, MFA codes, or recovery codes. If POST outcome or
revocation is unknown, clear local state and report that server-session
review is required; do not imply confirmed server logout. A login response
lost before cookie capture cannot be revoked by this client.

Replace unbounded initial WebKit cookie callback and the separate recovery
callback timer with a shared main-actor one-shot completion and independent
15-second deadline. A duplicate or late callback cannot resume twice or
convert timeout into success. The caller still binds the active web view,
authentication/foreground epoch and expected identity. Do not claim actual
web authentication from cookie completion alone: existing real HTTPS and
UI tests must see authenticated web identity and protected content.
Recovery verifies the same identity and release policy on the actual HTTPS
server before creating a fresh ephemeral browser; an unmounted/stopped
workspace cannot be revived by foreground probe. Cancel obsolete record
selection and confirmation state, show recovery progress, prevent duplicate
retry, and identify the actual actionable recovery button rather than the
parent container. No change to TLS trust, navigation policy, clinical
permissions, account revocation authority, operator approval or cookie scope.

## Tests and limitations

Three added native unit cases exercise immediate/late/duplicate cookie
handoff callbacks; successful and unconfirmed compensating logout after
identity or verification failure; unknown POST outcome without credential
replay. Injected transport is only used by unit tests; production app uses
the existing ephemeral HTTPS transport. Existing stale-view test expanded.
Actual MFA foreground journey uses the uniquely identified button and still
requires authenticated web content, not just native identity or recovery UI.
Native exact development acceptance increases from 28 to 31 tests (19 unit,
12 UI) plus one consumer-candidate case; no skips or failure relaxation.
The UI's bound after the actual recovery tap allows for the existing HTTP
checks and the bounded cookie handoff. No additional automatic retry or
credential replay is permitted.

Fresh exact CI is mandatory; macOS/Xcode are unavailable in the local
engineering environment. This is synthetic software/security behavior, not
clinical validation, physical-device acceptance, native stability assurance,
or Apple distribution approval. Source states remain unchanged; no live
provider, external corpus, real patients, proprietary Beam data, protected
merge, deployment, billing, Apple purchases or Claude review.

Next: confirm exact native suite and zero active-session cleanup. If native
regression remains, inspect its stage-specific outputs and isolate the
failure rather than weakening assertions. Once stable, return to the
medical-brain fresh structured-assessment and independent curated Qdrant
eligibility boundaries.
