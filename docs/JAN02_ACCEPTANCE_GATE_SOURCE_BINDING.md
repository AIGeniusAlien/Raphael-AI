# Acceptance-gate source binding (2027-01-02)

The release-evidence hardening in PR #51 added exact clean source identity to
`dev_verify` and the synthetic preview preflight. This increment extends the
same contract to `full_system_acceptance.py` and
`physician_evaluation_gate.py`.

Both gates now reject legacy reports without matching clean start/end SHA
observations, malformed or contradictory execution metadata, and CI evidence
whose individual jobs do not report the exact SHA they tested. The full-system
matrix still reports unrelated subsystem results independently when one local
check is absent. The physician gate remains an engineering-readiness gate only;
it cannot establish clinician review or clinical authorization.

Tests cover missing identity, per-job SHA mismatch, nonzero execution metadata,
duplicate checks, skipped required checks and the preserved distinction between
software evidence and clinical/production acceptance. All data are synthetic.

This does not authenticate unsigned CI transcription, detect malicious host
state, prove data provenance, establish specialty competence, or authorize
deployment. Physical-device, hosted staging, independent security, clinical,
privacy and regulatory evidence remain separate blockers.
