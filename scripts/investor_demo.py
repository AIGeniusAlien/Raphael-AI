"""Repeatable clinician + patient demonstration on one synthetic database.

  python -m scripts.investor_demo prepare --directory ~/raphael-demo
  python -m scripts.investor_demo run --directory ~/raphael-demo

`prepare` creates private keys, an encrypted database, random account passwords
and a fictional chart. `run` starts two loopback servers on that database: the
full synthetic development portal for the clinician, and the patient-only
consumer_candidate preview for the patient. `seed` fills an already configured
empty database (for example on an owner-authorized host) without starting anything.

AI is off unless --live-ai is given, which requires the owner's own provider
bindings and can incur provider charges. There is no simulated AI answer: with AI
off the workspace reports that no provider is configured. All people and
measurements are invented; nothing here is clinical content or validation.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TENANT = 'demo'
ACCOUNTS = (('clinician', 'demo-clinician', 'clinician'), ('patient', 'demo-patient', 'patient'),
            ('other_patient', 'demo-other-patient', 'patient'), ('administrator', 'demo-admin', 'org_admin'))
APPROVED_NOTE = 'Synthetic visit summary: fictional follow-up visit completed. Invented for a software demonstration.'
DRAFT_NOTE = 'SYNTHETIC UNSIGNED DRAFT: the patient account must not see this until a clinician approves it.'
SOURCE = 'Invented demonstration record'
ENTRIES = (
    {'kind': 'history', 'label': 'Fictional history', 'text': 'Invented history for a software demonstration. Not a real person.'},
    {'kind': 'medication', 'label': 'Example medication A', 'dose': 'Fictional entered dose'},
    {'kind': 'allergy', 'label': 'Example allergen B', 'reaction': 'Fictional reaction', 'severity': 'mild'},
    {'kind': 'lab', 'label': 'Example measurement C', 'value': 7.1, 'unit': 'demo units', 'reference_low': 4.0, 'reference_high': 6.0, 'recorded_at': '2026-06-01T12:00:00Z'},
    {'kind': 'lab', 'label': 'Example measurement C', 'value': 6.2, 'unit': 'demo units', 'reference_low': 4.0, 'reference_high': 6.0, 'recorded_at': '2026-09-01T12:00:00Z'},
    {'kind': 'lab', 'label': 'Example measurement C', 'value': 5.8, 'unit': 'demo units', 'reference_low': 4.0, 'reference_high': 6.0, 'recorded_at': '2026-12-01T12:00:00Z'},
)


def seed(engine):
    """Seed through the real authenticated API handlers, so roles and audit apply."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import text
    from dev_chart import install_chart
    from dev_portal import create_dev_user, install_dev_portal
    from dev_runtime import migrate
    migrate(engine)
    with engine.connect() as connection:
        if connection.execute(text('SELECT count(*) FROM dev_users')).scalar():
            raise ValueError('Demo seeding requires a database without accounts; nothing was changed.')
    credentials = {key: {'username': name, 'password': secrets.token_urlsafe(15)} for key, name, _ in ACCOUNTS}
    for key, name, role in ACCOUNTS:
        create_dev_user(engine, TENANT, name, credentials[key]['password'], role)
    app = FastAPI()
    install_chart(app, install_dev_portal(app, engine))
    with TestClient(app) as client:
        def post(path, body, **options):
            response = client.post('/api/dev' + path, **({'json': body} if not options else {'data': body, **options}))
            response.raise_for_status()
            return response.json()
        post('/login', {'tenant': TENANT, **credentials['clinician']})
        patient = post('/patients', {'name': 'Demo Patient (fictional)', 'patient_username': credentials['patient']['username'], 'dob': '1980-01-01'})['id']
        other = post('/patients', {'name': 'Other Demo Patient (fictional)', 'patient_username': credentials['other_patient']['username']})['id']
        for entry in ENTRIES:
            post(f'/patients/{patient}/entries', {**entry, 'source': SOURCE})
        plan = post(f'/patients/{patient}/entries', {'kind': 'care_plan', 'label': 'Fictional care plan', 'text': 'Invented plan text. Not advice.', 'source': SOURCE})
        post(f"/chart-entries/{plan['id']}/approve", {'revision': plan['revision']})
        note = post(f'/patients/{patient}/notes', {'content': APPROVED_NOTE})
        post(f"/notes/{note['id']}/approve", {})
        post(f'/patients/{patient}/notes', {'content': DRAFT_NOTE})
        post(f'/patients/{patient}/documents', {'title': 'Fictional shared document', 'visibility': 'care_team'},
             files={'file': ('demo.txt', b'Invented document for a software demonstration.', 'text/plain')})
        post('/logout', {})
    return {'synthetic_only': True, 'tenant': TENANT, 'accounts': credentials, 'patient_id': patient, 'other_patient_id': other}


def write_private(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def prepare(directory):
    from dev_keys import create_key_file, load_key_file
    from protected_database import application_engine
    directory = Path(directory).expanduser().absolute()
    if directory.is_relative_to(ROOT):
        raise ValueError('Keep demo keys and credentials outside the source checkout.')
    directory.mkdir(mode=0o700)
    (directory / 'control').mkdir(mode=0o700)
    for name in ('database', 'mfa', 'document'):
        create_key_file(directory / (name + '.key'))
    with patch.dict(os.environ, {'RAPHAEL_DEV_SYNTHETIC_ONLY': '1'}):
        engine = application_engine('sqlite:///' + str(directory / 'synthetic.db'), encrypted=True,
                                    encryption_key=load_key_file(directory / 'database.key'))
        try:
            write_private(directory / 'credentials.json', seed(engine))
        finally:
            engine.dispose()
    return directory


def environments(directory, live_ai=False, public_origin=None):
    """Return (clinician, patient) environments; provider keys never reach the patient server."""
    from dev_hosting import public_host
    from dev_start import runtime_environment
    directory = Path(directory).expanduser().absolute()
    arguments = ('sqlite:///' + str(directory / 'synthetic.db'),)
    keys = {name + '_key_file': directory / (name + '.key') for name in ('document', 'mfa', 'database')}
    if live_ai and not all(os.environ.get(name) for name in ('LLM_API_KEY', 'LLM_BASE_URL', 'LLM_MODEL', 'QDRANT_URL', 'QDRANT_API_KEY')):
        raise ValueError('--live-ai requires all five owner-supplied provider bindings; none are included.')
    clinician = runtime_environment(*arguments, live_ai, **keys)
    for name in ('RAPHAEL_RELEASE_SCOPE', 'RAPHAEL_RELEASE_PAUSE_FILE', 'RAPHAEL_PUBLIC_ORIGIN'):
        clinician.pop(name, None)
    patient = runtime_environment(*arguments, False, **keys)
    patient.update(RAPHAEL_RELEASE_SCOPE='consumer_candidate', RAPHAEL_RELEASE_PAUSE_FILE=str(directory / 'control' / 'paused'))
    if public_origin:
        public_host(public_origin)
        patient['RAPHAEL_PUBLIC_ORIGIN'] = public_origin
    return clinician, patient


def run(directory, clinician_port, patient_port, live_ai=False, public_origin=None):
    import httpx
    configured = environments(directory, live_ai, public_origin)
    servers = []

    def interrupt(*_):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for environment, port in zip(configured, (clinician_port, patient_port)):
            servers.append(subprocess.Popen([sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', str(port), '--no-access-log'],
                                            cwd=ROOT, env=environment, start_new_session=True))
            # Start one at a time: both processes migrate the same database.
            deadline = time.monotonic() + 60
            with httpx.Client(trust_env=False, timeout=2) as client:
                while True:
                    if servers[-1].poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('A demo server did not become ready.')
                    try:
                        if client.get(f'http://127.0.0.1:{port}/readyz').status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(.1)
        # Browsers share cookies across ports of one hostname. Two hostnames keep
        # the clinician and patient sessions separate in a single browser.
        print(f'Clinician workspace: http://127.0.0.1:{clinician_port}/', flush=True)
        print('Patient preview:     ' + (public_origin or f'http://localhost:{patient_port}/'), flush=True)
        print('Accounts: ' + str(Path(directory).expanduser().absolute() / 'credentials.json') + ' (private; do not screen-share)', flush=True)
        print('AI: ' + ('owner-configured live provider; charges may apply' if live_ai else 'off; the workspace reports no provider configured'), flush=True)
        print('Synthetic demonstration only. Press Ctrl-C to stop both servers.', flush=True)
        while all(server.poll() is None for server in servers):
            time.sleep(.5)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for server in servers:
            if server.poll() is None:
                server.terminate()
        for server in servers:
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        signal.signal(signal.SIGTERM, previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    item = commands.add_parser('prepare', help='Create a new private demo directory')
    item.add_argument('--directory', type=Path, required=True)
    item = commands.add_parser('run', help='Start both loopback demo servers')
    item.add_argument('--directory', type=Path, required=True)
    item.add_argument('--clinician-port', type=int, default=8000)
    item.add_argument('--patient-port', type=int, default=8001)
    item.add_argument('--live-ai', action='store_true')
    item.add_argument('--public-origin', help='Owner-authorized HTTPS origin forwarded to the patient port only')
    item = commands.add_parser('seed', help='Seed the empty database named by DATABASE_URL')
    item.add_argument('--credentials-output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            print('Demo ready in ' + str(prepare(args.directory)) + '. Passwords are only in credentials.json there.')
            return 0
        if args.command == 'run':
            return run(args.directory, args.clinician_port, args.patient_port, args.live_ai, args.public_origin)
        from protected_database import application_engine
        if args.credentials_output.exists():
            raise ValueError('Choose a new credentials file; nothing was changed.')
        engine = application_engine(os.environ.get('DATABASE_URL', ''))
        try:
            write_private(args.credentials_output, seed(engine))
        finally:
            engine.dispose()
        print('Synthetic demo accounts and records created. Move the credentials file to private storage.')
        return 0
    except FileExistsError:
        parser.exit(2, 'Refused: choose a new demo directory; nothing was overwritten.\n')
    except (ValueError, RuntimeError) as error:
        parser.exit(2, 'Refused: ' + str(error) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
