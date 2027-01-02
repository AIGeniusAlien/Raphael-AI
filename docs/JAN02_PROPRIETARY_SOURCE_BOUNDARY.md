# Proprietary-source intake boundary — January 2, 2027

## Bounded change

Synthetic development source intake now rejects `beamtx.com`,
`beamtherapeutics.com`, and their subdomains in the shared public-URL
validator. The check runs before manual source or source-packet persistence,
so a rejected URL cannot create a pending version, review receipt, audit entry,
or search index row. Public research from other hosts is not classified as
proprietary by this check; permission and licensing remain explicit review
requirements.

This is a source-boundary safeguard, not a copyright determination, clinical
validation, or approval of any other source. No Beam material was accessed.

## Verification

- `test_proprietary_beam_domains_are_rejected_before_persistence`: three exact
  and subdomain host cases return HTTP 422 and leave the source table unchanged.
- Existing URL, permission, packet, provenance and registry tests remain
  green: 29 Python tests in the focused source suite.
- `python -m py_compile dev_knowledge.py tests/test_dev_knowledge.py` and
  `git diff --check` pass.

## Traceability

Addresses the founder directive restriction on proprietary Beam material and
supports MK-012 / KNOW-017–023 source authorization boundaries. It does not
promote any canonical requirement to clinically verified or deployment-ready.
