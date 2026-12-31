# 2026-12-31 native export acceptance recovery candidate

## Recovered remote baseline

- PR #8, `bea4155b6268bf84216b661ca75c283f8edfe452`, workflow 52957924186: all four jobs passed, including 29 native cases across both profiles.
- PR #9, `851d9578753c7fb6bcf043c9666473ca900a573a`, workflow 52965758595: regression passed (494 Python, 81 frontend, 13 Chromium, 6 mobile-source tests; nine checks passed, three skipped), engineering-watch and dependency-audit passed. Native job 163989316575 failed (27 passed, one failed, zero skipped; candidate profile was not executed).
- The failure was `testNativePatientExportCopyAndSystemShareCancellation`: the text field did not begin with JSON and parsing failed. Copy success was logged around 12:45:49Z; the logout completed around 12:46:06Z; the long-press on the username field then waited roughly 60 seconds for XCUITest idle, and Paste was tapped at about 12:47:11Z. The elapsed interval exceeded the intended 60-second clipboard expiration. Expiration is a plausible explanation, not proven as the sole cause. The HTTPS export responses succeeded. This does not establish an application copy defect.

## Candidate scope

Keep application copy/session/authorization/expiry behavior unchanged. After the confirmed native UI copy, check the clipboard change count and emit a fixed readiness marker immediately. On the authenticated synthetic development macOS CI profile, the streaming log observer invokes `xcrun simctl pbpaste` with the exact selected simulator UDID (no default/booted selector), verifies the received UTF-8 JSON's format, patient/tenant/role, exactly one owned synthetic record, unlinked-record exclusion and credential exclusion. Only a pass/fail status is written to the console/log; actual bytes and tool errors are withheld, and a missing, duplicate or failed probe fails the gate. Disable Xcode parallel test cloning so the test and observer target the same simulator. Keep actual logout, fresh export, system share presentation/cancellation and final logout; retain the separate real password-manager paste test. Do not paste sensitive export JSON into a login input.

The clipboard test changes the verification interface from user-paste-into-login (previously historically verified) to an immediate host-side clipboard inspection; it is not a new verification of paste into an arbitrary third-party app. The 60-second local-only expiry remains unchanged, and a timed expiry test is not added in this slice. The macOS behavior of the probe is pending this candidate's actual CI; source-level checks alone cannot establish it.

## Local verification

23 focused native fixture/log/profile/probe Python tests passed, including seven new tests for correct ownership, unsafe or malformed payloads, exact simulator selection, timeout/tool failures, missing/duplicate/failed marker handling, non-development scope and safe logging. These use synthetic bytes and mocked process boundaries, not Xcode or a real clipboard. Engineering and platform acceptance ledgers each retained all 1,169 requirements; the source-derived founder scope audit confirms whole scope is not accepted. No canonical requirement states are promoted.

The remaining acceptance gates include fresh current-source macOS CI, physical-device testing, independent clinical validation, full founder-scope role and specialty workflows, review-gated evidence intake, and release authorization. No real patient data, external source payload, production activity or proprietary material was used.
