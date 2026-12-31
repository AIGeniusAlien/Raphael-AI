# December 31 CI recovery candidate

Baseline: founder audit draft PR #7, exact remote SHA `3ceba4753e98e40539900c2996ffcfc5429e3876`, tree `47299a9fdcd96c9c2e10790ca65fdbf6e62f5514` matched the existing local parent tree.

[Baseline CI 52922152256](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/52922152256): engineering-watch and iOS simulator succeeded; regression failed in Chromium (474 Python tests and 76 frontend tests passed, 12 Chromium tests ran with one failure); dependency-audit failed in pip-audit. Previous PR #6 and #5 development runs also failed regression and dependency audit; PR #5 separate iOS release compile passed. Historical PR #4 run 43293904781 passed. None proves the current candidate.

## Candidate changes

Recover the existing unpublished dependency remediation: updated pins, synchronized manifests, removed the unused general-purpose Pillow parser in favor of bounded grayscale PNG encoding, independent CRC/pixel readback tests, and collect all available audit results without suppressing failures. See [recovered advisory inventory and prior test observations](DEC31_DEPENDENCY_REMEDIATION.json). The prior overlay is not installed in this run; those observations are not newly reproduced results.

Added explicit required CPU-build presence/uniqueness to the supplementary advisory scan. CI requires exactly one installed torch==2.15.0+cpu, and any missing, wrong, duplicate or conflicting build fails the report. Malformed advisory withdrawal metadata now fails instead of silently suppressing entries; upstream metadata does not attest binary contents.

Recover the investor-demo browser correction: consumer candidate is the restricted personal-records preview, not the development patient chatbot; test restricted static paths, logout and record DOM clearing. Preview waits for policy/session initialization, blocks sign-in until the correct scope is known, and rejects stale authentication responses. Node controller tests and a Chromium intercepted-fixture race test exercise this ordering without real data. Existing server enforcement remains unchanged.

These two corrections address the observed failing baseline CI jobs. Other recovered local changes (discovery, referrals, documentation and intelligence) are intentionally excluded from this candidate and must receive their own source review and test evidence.

## Current-run verification

- Dependency suite: 9 tests ran, 8 passed, 1 skipped (optional local ML absent). New cases exercise missing/wrong/duplicate CPU builds and invalid withdrawal metadata.
- Required legacy frontend suite: 4 passed. Preview controller suite: 2 passed.
- Full Python discovery on recovered dirty workspace: 189 outcomes, 2 failures, 50 errors, 1 skipped; missing SQLAlchemy, OpenAI, Qdrant client, pydicom prevent complete collection/startup. The count includes unrelated recovered work, so is **not** candidate acceptance.
- Actual Chromium fixture attempt: blocked because system chromium wrapper has no /usr/lib/chromium/chromium binary. Imaging suite import blocked by missing pydicom.
- Python syntax checks and git diff --check pass. No clinical validation, real patient data, live source ingestion, provider calls, deployment, billing, Apple submission or merge.

Fresh candidate CI must prove the full lock install/pip check, all scans, actual offline ML compatibility, synthetic backend and Chromium workflows, native iOS and engineering-watch. Clinical/public/operational release remains blocked. This is an engineering repair candidate, not a security guarantee.
