"""Audit installed local-version builds against public PyPI advisory metadata.

pip-audit may skip versions such as torch==2.15.0+cpu because PyPI only
publishes 2.15.0. This supplementary check audits their public base version;
it does not independently attest the CPU binary or replace pip-audit.
Network/missing metadata failures fail closed, with a machine-readable report.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import urllib.parse
import urllib.request
from packaging.version import Version
from packaging.utils import canonicalize_name


def audit_distribution(name, installed_version, fetch=None):
    public_version = Version(installed_version).public
    url = f'https://pypi.org/pypi/{urllib.parse.quote(name, safe="")}/{public_version}/json'
    if fetch is None:
        def fetch(url):
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.load(response)
    result = {'name': name, 'installed_version': installed_version,
              'public_version': public_version, 'source': url}
    try:
        metadata = fetch(url)
        # Missing advisory data is an error, never a clean result.
        advisories = metadata['vulnerabilities']
        if not isinstance(advisories, list):
            raise ValueError('invalid vulnerability metadata')
        # Invalid entries must not silently disappear as 'withdrawn'.
        for advisory in advisories:
            if not isinstance(advisory, dict) or not isinstance(advisory.get('id'), str) or not advisory['id'].strip():
                raise ValueError('invalid advisory identifier')
            withdrawn = advisory.get('withdrawn')
            if withdrawn is not None:
                if not isinstance(withdrawn, str):
                    raise ValueError('invalid advisory withdrawal metadata')
                datetime.fromisoformat(withdrawn)
        result['vulnerabilities'] = [v for v in advisories if v.get('withdrawn') is None]
        result['status'] = 'vulnerable' if result['vulnerabilities'] else 'no_public_advisories'
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--require-local', metavar='NAME==VERSION', action='append', default=[],
                        help='Fail unless this exact local-version build is installed and audited.')
    args = parser.parse_args(argv)
    required = []
    for entry in args.require_local:
        try:
            name, version = entry.split('==', 1)
            version = Version(version)
            if not name.strip() or version.local is None:
                raise ValueError()
            required.append((canonicalize_name(name), version))
        except ValueError:
            parser.error('--require-local needs NAME==VERSION with a local version, e.g. torch==2.15.0+cpu')
    all_distributions = sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())
    distributions = [(name, version) for name, version in all_distributions if Version(version).local is not None]
    results = [audit_distribution(name, version) for name, version in distributions]
    installed = [(canonicalize_name(name), Version(version)) for name, version in all_distributions]
    missing = [f'{name}=={version}' for name, version in required if installed.count((name, version)) != 1
               or sum(n == name for n, _ in installed) != 1]
    report = {'required_local_builds': [f'{name}=={version}' for name, version in required],
              'missing_or_ambiguous_required_builds': missing,
              'scope': 'Installed local-version builds; supplement to pip-audit. Public metadata does not independently attest binary contents.',
              'results': results}
    encoded = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end='')
    return int(bool(missing) or any(r['status'] != 'no_public_advisories' for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
