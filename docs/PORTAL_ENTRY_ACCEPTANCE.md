# Role-specific portal entry — 2026-12-31
## Scope
Founder priority: separate patient and physician experiences, with Raphael conversations as the primary entry to their respective workspaces. Preserve the cumulative master specification and all existing requirements; do not represent a navigational improvement as a full clinical platform.
- Authenticated clinician: clinical copilot is the primary entry; evidence, chart, documentation, procedure and coordination tooling remains accessible.
- Authenticated patient: health education conversation is primary, separate from clinician-reviewed notes; existing own-record and authorized-sharing controls are retained.
- Organization administrator: existing administrator redirect and permissions are unchanged.
- Unknown role: fails closed in the web entry controller, with no patient-record fetch. Sign-out clears role-specific entry and existing chart data. Server-side authorization and synthetic-only policy remain unchanged.
- Responsive entry and visible keyboard focus; actual Chromium verification is pending on this revision.
## Traceability and evidence
PH-007 and PP-019 in the canonical requirements matrix remain partial. This is an additive navigation increment, not new intelligence, broader clinical capability, a safety validation, or authorization for real patients. All 1,169 requirements and canonical states remain unchanged.
Local JavaScript suite: 75 passed, including 20 portal controller tests with new authenticated-role visibility, logout and unknown-role isolation regression cases. Browser demonstration now asserts correct role entry at desktop and mobile viewport widths, sign-out hiding, and mobile overflow; new assertions require current-source CI. Python suite attempted locally; environment lacks pinned runtime dependencies, so it cannot establish backend acceptance. 
## Remaining role and release work
The current implemented account roles are patient, clinician and organization administrator. Specialty-specific physicians, nursing, pharmacy, hospital operations, research and other professional workflows remain to be reconciled against the full historical founder requirements, mapped to explicit permission contracts and tested end to end. Do not equate existing task modules with independently accepted role portals. Do not infer a patient's role or scope from a UI choice. The original conversational goals also require persistent session history, voice/multimodal, evidence, clinician review, safe escalation, and complete role-specific workflows to be assessed separately.
No deployment, signing, external communication, real patient data, clinical claims or regulatory acceptance. Synthetic demo only until appropriate release gates are met.
