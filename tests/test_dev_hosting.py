"""Hosted consumer_candidate boundary behind a TLS-terminating proxy."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
import httpx

from dev_hosting import PublicOrigin, hosting_issues, install_public_origin, public_host
from dev_verify import isolated_environment
from scripts.staging_smoke import smoke

ROOT = Path(__file__).resolve().parents[1]
HOST = 'raphael-staging.example.org'
ORIGIN = 'https://' + HOST


def configuration(directory):
    return {'RAPHAEL_DEV_PORTAL': '1', 'RAPHAEL_DEV_SYNTHETIC_ONLY': '1', 'RAPHAEL_RELEASE_SCOPE': 'consumer_candidate',
            'RAPHAEL_PUBLIC_ORIGIN': ORIGIN, 'DATABASE_URL': 'sqlite:///' + str(directory) + '/state/synthetic.db',
            'RAPHAEL_RELEASE_PAUSE_FILE': str(directory) + '/control/paused', 'RAPHAEL_DATABASE_ENCRYPTED': '1',
            'RAPHAEL_DATABASE_ENCRYPTION_KEY': Fernet.generate_key().decode(), 'RAPHAEL_MFA_ENCRYPTION_KEY': Fernet.generate_key().decode()}


class HostingBoundaryTests(unittest.TestCase):
    def test_origin_must_be_one_bare_public_https_host(self):
        self.assertEqual(public_host(ORIGIN), HOST)
        for value in (None, '', 'http://' + HOST, ORIGIN + '/', ORIGIN + ':443', ORIGIN + ':x', ORIGIN + '?a=b', 'https://u:p@' + HOST,
                      'https://localhost', 'https://x.test', 'https://x.local', 'https://192.0.2.1', 'https://RAPHAEL.example.org',
                      ORIGIN + ',https://second.example.org', 'https://bad_host.example.org', '*'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                public_host(value)

    def test_origin_is_opt_in_and_never_available_to_the_full_development_portal(self):
        app = FastAPI()
        self.assertIsNone(install_public_origin(app, {}))
        self.assertEqual(app.user_middleware, [])
        for scope in (None, 'development'):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                install_public_origin(app, {'RAPHAEL_PUBLIC_ORIGIN': ORIGIN, **({'RAPHAEL_RELEASE_SCOPE': scope} if scope else {})})

    def test_scheme_host_and_edge_rules(self):
        app = FastAPI()
        app.add_middleware(PublicOrigin, host=HOST)

        @app.get('/seen')
        def seen(request: Request):
            return {'url': str(request.url), 'client': request.client.host}

        @app.get('/readyz')
        def ready():
            return {'status': 'ready'}
        with TestClient(app, base_url='http://internal-proxy') as client:
            good = {'Host': HOST, 'X-Forwarded-Proto': 'https', 'X-Forwarded-For': '203.0.113.9'}
            result = client.get('/seen', headers=good)
            self.assertEqual(result.json(), {'url': ORIGIN + '/seen', 'client': 'testclient'})
            self.assertEqual(client.get('/readyz').status_code, 200)
            for changed, code in (({'Host': 'attacker.example.org'}, 421), ({'Host': HOST + ':8443'}, 421),
                                  ({'Host': 'attacker.example.org', 'X-Forwarded-Host': HOST}, 421),
                                  ({'X-Forwarded-Proto': 'http'}, 400), ({'X-Forwarded-Proto': 'https, http'}, 400), ({'X-Forwarded-Proto': ''}, 400)):
                with self.subTest(changed=changed):
                    self.assertEqual(client.get('/seen', headers={**good, **changed}).status_code, code)
            self.assertEqual(client.get('/seen', headers={'Host': HOST}).status_code, 400)

    def test_preflight_names_each_unsafe_setting_without_values(self):
        with tempfile.TemporaryDirectory() as directory, patch('dev_hosting.EPHEMERAL', ()):
            good = configuration(Path(directory).resolve())
            self.assertEqual(hosting_issues(good), [])
            cases = (({'RAPHAEL_RELEASE_SCOPE': 'development'}, 'consumer_candidate_scope_required'),
                     ({'RAPHAEL_DEV_SYNTHETIC_ONLY': '0'}, 'synthetic_portal_flags_required'),
                     ({'RAPHAEL_PUBLIC_ORIGIN': 'http://x.example.org'}, 'public_https_origin_required'),
                     ({'DATABASE_URL': 'sqlite:///relative.db'}, 'durable_absolute_sqlite_path_required'),
                     ({'DATABASE_URL': 'postgresql://user:SECRET@db/x'}, 'durable_absolute_sqlite_path_required'),
                     ({'DATABASE_URL': 'sqlite:///' + str(ROOT) + '/x.db'}, 'durable_absolute_sqlite_path_required'),
                     ({'RAPHAEL_RELEASE_PAUSE_FILE': ''}, 'durable_operator_pause_file_required'),
                     ({'RAPHAEL_DATABASE_ENCRYPTED': '0'}, 'encrypted_database_mode_required'),
                     ({'RAPHAEL_MFA_ENCRYPTION_KEY': 'SECRET'}, 'valid_raphael_mfa_encryption_key_required'),
                     ({'RAPHAEL_MFA_ENCRYPTION_KEY': good['RAPHAEL_DATABASE_ENCRYPTION_KEY']}, 'distinct_component_keys_required'))
            for change, issue in cases:
                with self.subTest(issue=issue):
                    result = hosting_issues({**good, **change})
                    self.assertEqual(result, [issue])
                    self.assertNotIn('SECRET', json.dumps(result))
        temporary = hosting_issues({**good, 'DATABASE_URL': 'sqlite:////tmp/x.db'})
        self.assertIn('durable_absolute_sqlite_path_required', temporary)

    def test_render_blueprint_supplies_everything_except_private_owner_values(self):
        import yaml
        service = yaml.safe_load((ROOT / 'render.yaml').read_text())['services'][0]
        self.assertIs(service['autoDeploy'], False)
        values = {item['key']: item.get('value') for item in service['envVars']}
        private = {item['key'] for item in service['envVars'] if item.get('sync') is False}
        self.assertEqual(private, {'RAPHAEL_PUBLIC_ORIGIN', 'RAPHAEL_DATABASE_ENCRYPTION_KEY', 'RAPHAEL_MFA_ENCRYPTION_KEY'})
        self.assertEqual(set(hosting_issues(values)), {'public_https_origin_required', 'valid_raphael_database_encryption_key_required',
                                                       'valid_raphael_mfa_encryption_key_required'})
        for value in (values['DATABASE_URL'].removeprefix('sqlite:///'), values['RAPHAEL_RELEASE_PAUSE_FILE']):
            self.assertTrue(Path(value).is_relative_to(service['disk']['mountPath']))
        self.assertEqual(values['PYTHON_VERSION'], (ROOT / 'runtime.txt').read_text().strip())


@unittest.skipUnless(os.name == 'posix', 'Staging entrypoint requires POSIX.')
class StagingEntrypointTests(unittest.TestCase):
    """The real run_staging.sh and main:app, reached through an UNTRUSTED proxy hop."""

    def launch(self, environment):
        base = isolated_environment()
        base.update(environment, RAPHAEL_BIND_HOST='0.0.0.0', PATH=str(Path(sys.executable).parent) + os.pathsep + base['PATH'],
                    # uvicorn trusts loopback by default, which would hide the hosted
                    # failure in this test; a managed proxy is never on loopback.
                    FORWARDED_ALLOW_IPS='192.0.2.255')
        return base

    def test_public_bind_refuses_full_development_portal(self):
        environment = self.launch({'RAPHAEL_DEV_PORTAL': '1', 'RAPHAEL_DEV_SYNTHETIC_ONLY': '1', 'DATABASE_URL': 'sqlite:////srv/x/synthetic.db'})
        result = subprocess.run(['bash', 'run_staging.sh'], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertIn('consumer_candidate_scope_required', result.stdout)

    def test_hosted_candidate_sign_in_isolation_pause_and_restart(self):
        # Home, not the temp tree: the preflight correctly rejects ephemeral paths.
        with tempfile.TemporaryDirectory(prefix='.raphael-hosting-', dir=Path.home()) as directory:
            private = Path(directory).resolve()
            environment = self.launch(configuration(private))
            (private / 'state').mkdir(mode=0o700)
            credentials_file = private / 'credentials.json'
            subprocess.run([sys.executable, '-m', 'scripts.investor_demo', 'seed', '--credentials-output', str(credentials_file)],
                           cwd=ROOT, env=environment, check=True, capture_output=True, timeout=120)
            self.assertEqual(credentials_file.stat().st_mode & 0o777, 0o600)
            credentials = json.loads(credentials_file.read_text())
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                environment['PORT'] = str(sock.getsockname()[1])
            hop = {'Host': HOST, 'X-Forwarded-Proto': 'https', 'X-Forwarded-For': '203.0.113.9'}
            for attempt in ('first start', 'restart keeps accounts and records'):
                with self.subTest(attempt), tempfile.TemporaryFile(mode='w+') as log:
                    process = subprocess.Popen(['bash', 'run_staging.sh'], cwd=ROOT, env=environment, stdout=log, stderr=log, start_new_session=True)
                    try:
                        # The Secure cookie is replayed by hand because this test hop is plain HTTP.
                        with httpx.Client(base_url='http://127.0.0.1:' + environment['PORT'], trust_env=False, timeout=10, headers=hop) as web:
                            deadline = time.monotonic() + 45
                            while True:
                                if process.poll() is not None or time.monotonic() > deadline:
                                    log.seek(0)
                                    self.fail(log.read()[-2000:])
                                try:
                                    if web.get('/readyz').status_code == 200:
                                        break
                                except httpx.TransportError:
                                    pass
                                time.sleep(.1)
                            checks = smoke(EdgeClient(web), ORIGIN, credentials)
                            self.assertEqual([name for name, passed in checks.items() if not passed], [])
                            self.assertEqual(web.get('/', headers={'Host': 'attacker.example.org'}).status_code, 421)
                            self.assertEqual(web.get('/', headers={'X-Forwarded-Proto': 'http'}).status_code, 400)
                            pause = private / 'control' / 'paused'
                            self.assertEqual((private / 'control').stat().st_mode & 0o777, 0o700)
                            pause.touch(mode=0o600)
                            self.assertTrue(web.get('/api/dev/release-policy').json()['operator_paused'])
                            pause.unlink()
                        self.assertNotEqual((private / 'state' / 'synthetic.db').read_bytes()[:15], b'SQLite format 3')
                    finally:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()


class EdgeClient:
    """Minimal browser-side cookie holder for the TLS side of the simulated proxy."""

    def __init__(self, client):
        self.client, self.cookie = client, None

    def request(self, method, path, **options):
        headers = dict(options.pop('headers', None) or {})
        if self.cookie:
            headers['Cookie'] = self.cookie
        self.client.cookies.clear()
        response = self.client.request(method, path, headers=headers, **options)
        value = response.headers.get('set-cookie')
        if value:
            pair = value.split(';', 1)[0]
            self.cookie = None if pair.split('=', 1)[1].strip('"') == '' else pair
        return response

    def get(self, path, **options):
        return self.request('GET', path, **options)

    def post(self, path, **options):
        return self.request('POST', path, **options)


if __name__ == '__main__':
    unittest.main()
