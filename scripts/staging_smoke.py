"""Read-mostly smoke test for an owner-authorized consumer_candidate host.

  python -m scripts.staging_smoke --origin https://HOST --credentials credentials.json --output NEW.json

Uses only the synthetic accounts created by scripts.investor_demo. It signs in and
out, never changes records, and reports check names, never credentials or record
text. A pass is a bounded technical result for one host at one time: not device,
privacy, security, clinical or distribution approval.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path


def smoke(client, origin, credentials):
    """Run against an httpx-compatible client whose base URL is the target host."""
    checks = {}
    same = {'Origin': origin}

    def get(path):
        return client.get(path, headers=same)

    def post(path, body, headers=None):
        return client.post(path, json=body, headers=headers or same)

    def login(account, headers=None):
        return post('/api/dev/login', {'tenant': credentials['tenant'], **credentials['accounts'][account]}, headers)
    checks['health_and_readiness'] = get('/healthz').status_code == 200 and get('/readyz').status_code == 200
    policy = get('/api/dev/release-policy')
    manifest = policy.json() if policy.status_code == 200 else {}
    checks['patient_only_candidate_scope'] = (manifest.get('scope') == 'consumer_candidate'
        and manifest.get('operator_paused') is False and manifest.get('public_distribution_authorized') is False
        and manifest.get('clinical_production_authorized') is False)
    checks['anonymous_records_denied'] = get('/api/dev/patients').status_code == 401
    checks['foreign_origin_denied'] = login('patient', {'Origin': 'https://foreign.example.org'}).status_code == 403
    response = login('patient')
    checks['patient_sign_in'] = response.status_code == 200
    cookie = response.headers.get('set-cookie', '').lower()
    checks['session_cookie_secure'] = all(part in cookie for part in ('secure', 'httponly', 'samesite=strict'))
    records = get('/api/dev/patients')
    checks['own_record_only'] = records.status_code == 200 and [row['id'] for row in records.json()] == [credentials['patient_id']]
    checks['strict_transport_header'] = 'strict-transport-security' in records.headers
    checks['other_patient_denied'] = get(f"/api/dev/patients/{credentials['other_patient_id']}").status_code == 404
    notes = get(f"/api/dev/patients/{credentials['patient_id']}/notes")
    checks['approved_notes_only'] = notes.status_code == 200 and bool(notes.json()) and all(row['status'] == 'approved' for row in notes.json())
    checks['own_export'] = get('/api/dev/account/export').status_code == 200
    checks['clinical_tools_denied'] = all(get(path).status_code == 403 for path in
        ('/static/intelligence.html', '/api/dev/intelligence/threads', '/api/dev/jobs', '/docs'))
    checks['patient_sign_out'] = post('/api/dev/logout', {}).status_code == 200 and get('/api/dev/session').status_code == 401
    clinician = login('clinician')
    checks['clinician_denied'] = clinician.status_code == 200 and get('/api/dev/patients').status_code == 403
    checks['clinician_sign_out'] = post('/api/dev/logout', {}).status_code == 200
    return checks


def main(argv=None):
    import httpx
    from dev_hosting import public_host
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--origin', required=True)
    parser.add_argument('--credentials', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        host = public_host(args.origin)
        credentials = json.loads(args.credentials.read_text(encoding='utf-8'))
        if credentials.get('synthetic_only') is not True:
            raise ValueError('Only a synthetic demo credentials file is accepted.')
    except (OSError, ValueError) as error:
        parser.exit(2, 'Refused: ' + (str(error) if type(error) is ValueError else 'unreadable credentials file.') + '\n')
    error_type = None
    try:
        with httpx.Client(base_url=args.origin, timeout=20, follow_redirects=False) as client:
            checks = smoke(client, args.origin, credentials)
        with httpx.Client(timeout=20, follow_redirects=False) as client:
            try:
                plain = client.get('http://' + host + '/api/dev/release-policy')
                checks['plain_http_not_served'] = plain.status_code >= 300
            except httpx.TransportError:
                checks['plain_http_not_served'] = True
    except (httpx.HTTPError, KeyError, ValueError) as error:
        checks, error_type = {}, type(error).__name__
    report = {'status': 'passed' if checks and all(checks.values()) else 'failed', 'host': host, 'checks': checks,
              'error_type': error_type, 'generated_at': datetime.now(timezone.utc).isoformat(), 'physical_device_tested': False,
              'clinical_validation': False, 'public_distribution_authorized': False}
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
