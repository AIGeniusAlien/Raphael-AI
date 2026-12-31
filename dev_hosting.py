"""Fail-closed hosting boundary for the synthetic consumer_candidate preview.

A managed host terminates TLS and forwards plain HTTP from a non-loopback
address. Without an explicit public origin the application sees http://, so the
same-origin guard rejects every browser and native sign-in and the session
cookie loses its Secure attribute.

The operator names ONE public HTTPS origin. Forwarded client addresses and hosts
are never trusted: they cannot select an origin, and the existing per-connection
request budget still sees the proxy as one client.

Passing this check is not deployment, clinical, privacy or distribution approval.
"""
import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

HEALTH_PATHS = frozenset(('/healthz', '/readyz'))
RESERVED_SUFFIXES = ('.invalid', '.localhost', '.local', '.test')
LOOPBACK_BINDS = frozenset(('127.0.0.1', '::1', 'localhost'))
HOST = re.compile(r'(?=.{4,253}\Z)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+')
EPHEMERAL = ('/tmp', '/var/tmp', '/dev/shm')
KEYS = ('RAPHAEL_DATABASE_ENCRYPTION_KEY', 'RAPHAEL_MFA_ENCRYPTION_KEY')


def public_host(value):
    """Return the hostname of a bare public HTTPS origin or raise ValueError.

    Mirrors the native Release rule in mobile/scripts/validate_release.py, so a
    server origin accepted here can also be compiled into the iPhone build.
    """
    message = 'RAPHAEL_PUBLIC_ORIGIN must be one bare public HTTPS origin such as https://host.example.org.'
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise ValueError(message) from None
    host = url.hostname or ''
    if (value != 'https://' + host or port is not None or not HOST.fullmatch(host)
            or host.endswith(RESERVED_SUFFIXES) or all(part.isdigit() for part in host.split('.'))):
        raise ValueError(message)
    return host


class PublicOrigin:
    """Outermost ASGI layer: exact Host, required HTTPS edge, corrected scheme."""

    def __init__(self, app, host):
        self.app, self.host = app, host.encode('ascii')

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'websocket':
            await send({'type': 'websocket.close', 'code': 1008})
            return
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        # Platform probes use internal hosts and carry no session or record data.
        if scope['path'] in HEALTH_PATHS and scope['method'] == 'GET':
            return await self.app(scope, receive, send)
        hosts = [value.strip().lower() for name, value in scope['headers'] if name == b'host']
        edges = [part.strip().lower() for name, value in scope['headers']
                 if name == b'x-forwarded-proto' for part in value.split(b',')]
        if hosts != [self.host]:
            return await self.refuse(421, 'This service answers only at its configured public origin.', scope, receive, send)
        if not edges or any(edge != b'https' for edge in edges):
            return await self.refuse(400, 'An HTTPS connection is required.', scope, receive, send)
        return await self.app({**scope, 'scheme': 'https'}, receive, send)

    @staticmethod
    async def refuse(code, detail, scope, receive, send):
        response = JSONResponse({'detail': detail}, status_code=code,
                                headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
        await response(scope, receive, send)


def install_public_origin(app, environment=None):
    """Opt-in. Must be the last middleware installed so that it runs first."""
    env = os.environ if environment is None else environment
    value = env.get('RAPHAEL_PUBLIC_ORIGIN')
    if not value:
        return None
    host = public_host(value)
    if env.get('RAPHAEL_RELEASE_SCOPE') != 'consumer_candidate':
        raise ValueError('A public origin is permitted only with the patient-only consumer_candidate scope.')
    app.add_middleware(PublicOrigin, host=host)
    return host


def hosting_issues(environment, repository=None):
    """Return stable issue names only; never configuration values."""
    env = environment if isinstance(environment, Mapping) else {}
    root = Path(repository or Path(__file__).resolve().parent).resolve()
    issues = []
    if env.get('RAPHAEL_DEV_PORTAL') != '1' or env.get('RAPHAEL_DEV_SYNTHETIC_ONLY') != '1':
        issues.append('synthetic_portal_flags_required')
    if env.get('RAPHAEL_RELEASE_SCOPE') != 'consumer_candidate':
        issues.append('consumer_candidate_scope_required')
    try:
        public_host(env.get('RAPHAEL_PUBLIC_ORIGIN'))
    except ValueError:
        issues.append('public_https_origin_required')

    def durable(value):
        """Absolute and outside the checkout/temp trees a host discards on redeploy."""
        path = Path(value)
        if not path.is_absolute():
            return False
        path = path.resolve()
        return not any(path.is_relative_to(base) for base in (root, *(Path(item).resolve() for item in EPHEMERAL)))
    url = env.get('DATABASE_URL', '')
    if not url.startswith('sqlite:////') or '?' in url or not durable(url[len('sqlite:///'):]):
        issues.append('durable_absolute_sqlite_path_required')
    if not env.get('RAPHAEL_RELEASE_PAUSE_FILE') or not durable(env['RAPHAEL_RELEASE_PAUSE_FILE']):
        issues.append('durable_operator_pause_file_required')
    if env.get('RAPHAEL_DATABASE_ENCRYPTED') != '1':
        issues.append('encrypted_database_mode_required')
    from protected_database import key_bytes
    values = []
    for name in KEYS:
        try:
            values.append(key_bytes(env.get(name, '')))
        except ValueError:
            issues.append('valid_' + name.lower() + '_required')
    if len(values) != len(set(values)):
        issues.append('distinct_component_keys_required')
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check',))
    parser.parse_args(argv)
    issues = hosting_issues(os.environ)
    print(json.dumps({'hosted_synthetic_preview_configuration': 'blocked' if issues else 'accepted', 'issues': issues,
                      'deployment_performed': False, 'public_distribution_authorized': False,
                      'clinical_production_authorized': False}))
    return 2 if issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
