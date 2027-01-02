# Exact-source synthetic release preflight (2027-01-01)

Prior advanced candidate is draft PR #50, remote `1a47b2eca5775f66ba49ef70a4148caf8a19d384`; its regression and simulator were running at recovery. PR #49's regression, dependency audit, watch and unsigned Release compile passed, but fresh simulator acceptance was still running. No deployment or clinical acceptance was performed.

**Gap:** before this change, the report did not identify its checkout, so a previously passing report could be relabeled with a different `--verified-commit`. The supplied CI summary remains an unsigned, independently reviewed assertion.

`dev_verify` now records the actual Git HEAD and clean status before and after its checks. Untracked (non-ignored), staged and unstaged changes, missing Git, mismatched roots and a HEAD change during observation cannot be considered clean exact-source evidence. Git-specific environment overrides do not redirect the observation. A dirty checkout may still provide engineering diagnostics, but release preflight rejects it. Reports without the new additive identity are not release evidence. CI bounded summary includes both observed identities; no filenames or secrets are printed. Exact checkout commit must match all three provided SHA fields; do not relabel a PR merge commit as its head.

Trace: ACCEPT-001/002 (release checks), OPX-009 (readiness), SAFE-024 (no unauthorized release). Existing canonical rows/states remain unchanged. Tests exercise real temporary Git repositories and preflight denial for missing/dirty/mismatched evidence. The boundary observations are not signed attestations, cannot detect ignored files or modifications restored between snapshots, and do not independently authenticate CI, data, host or environment. No clinical, security certification, distribution or deployment approval follows.

Follow `CONTROLLED_SYNTHETIC_PREVIEW_HANDOFF.md` and independently review actual exact-commit GitHub Actions jobs before authorizing any patient-only synthetic preview. Broader hosted workflow, physical device, real clinical validation and regulatory/operational assessments remain blocked.
