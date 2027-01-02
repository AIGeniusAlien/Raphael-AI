# Native sign-out confirmation recovery candidate — 2027-01-01 Eastern

## Recovered failure and scope
PR #48 head `839749837462a247c16e1155b2917fc52e9ea095`, run
[53245424436](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53245424436),
regression, dependency-audit and engineering-watch succeeded. Native job
164890197161 failed after 19 unit cases passed and 11 of 12 development UI
cases passed, with candidate UI and cleanup/count acceptance incomplete.
In the real password-paste journey, paste met the sign-in requirement,
the protected patient note and chart appeared and readiness passed. Failure
was specifically the absence of the native confirmation after tapping
the settings sign-out row (RaphaelUITests.swift:129). The typed-password
journey passed the same step. Root cause is not conclusively established;
the existing single dynamic confirmation dialog multiplexed sign-out and
export and presents an avoidable UI-state/anchor dependency.

## Candidate and acceptance
- Settings now uses a dedicated fixed-title native sign-out alert, separate
  from the existing record-export action sheet. Sign-out still requires
  deliberate destructive confirmation, active scene and active identity.
  Cancel, dismissal, backgrounding and identity loss clear the pending intent;
  the existing memory-only cookie, HTTPS logout, and error handling are unchanged.
- Actual typed-password and password-paste XCTest journeys assert the dedicated
  alert, cancel, affirm the protected note still appears, open a fresh alert,
  confirm, then require cleared native session before clinician reauthentication.
  Candidate patient preview still confirms sign-out through its native alert.
- Source-only regression guards separation, cancellation and export actions;
  it does not exercise Swift or prove simulator acceptance.
- Traceability: RECOVER-005, MASTER-005, COMPLETE-001, RC-001, RC-004
  (preservation), COMPLETE-009 (unchanged web boundary). No canonical
  requirement state is promoted.

## Verification
Local Linux: all 123 Node frontend cases, seven mobile-source cases (including
the new guard), project structural audit, engineering ledger and platform
acceptance checks passed. Founder full-scope completion gate exits 2 as
expected (1,169 canonical requirements). Fresh full regression and macOS
Xcode on the exact candidate are required; this checkout has no Xcode.
Original founder PDFs and unavailable historical chats were not independently
re-read; preserved repository directives and source-derived audit apply.
No authorized live/provider calls, real patient data, production deployment,
billing, Apple purchases, clinical claims or independent Claude review.

## Next gate
Verify the exact draft PR CI, including clipboard authentication, cancel and
confirm, development and candidate cleanup with zero active sessions/provider
requests, and artifact counts. If failure persists, inspect the actual native
result bundle and accessibility hierarchy, not merely retry or weaken the
confirmation. Signing, physical-device accessibility, hosted synthetic
environment approval, independent clinical/security evaluation and release
authorization remain distinct gates.
