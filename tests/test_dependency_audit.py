import unittest
from pathlib import Path
import tomllib
from packaging.requirements import Requirement
from scripts.audit_dependency_versions import audit_distribution, main
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import redirect_stdout
import io
import json


class DependencyAuditTests(unittest.TestCase):
    def test_local_cpu_version_is_checked_against_public_version(self):
        urls = []
        result = audit_distribution('torch', '2.6.0+cpu', lambda url: urls.append(url) or {
            'vulnerabilities': [{'id': 'active', 'withdrawn': None}, {'id': 'withdrawn', 'withdrawn': '2026-01-01'}]})
        self.assertEqual(urls, ['https://pypi.org/pypi/torch/2.6.0/json'])
        self.assertEqual(result['status'], 'vulnerable')
        self.assertEqual([v['id'] for v in result['vulnerabilities']], ['active'])

    def test_failed_or_missing_metadata_never_passes(self):
        for fetch in (lambda url: {}, lambda url: {'vulnerabilities': None}):
            self.assertEqual(audit_distribution('torch', '2.15.0+cpu', fetch)['status'], 'error')
        def offline(url):
            raise OSError('offline')
        self.assertEqual(audit_distribution('torch', '2.15.0+cpu', offline)['status'], 'error')

    def test_malformed_withdrawal_cannot_hide_an_advisory(self):
        for item in ({'id': 'X', 'withdrawn': True}, {'id': 'X', 'withdrawn': {}},
                     {'id': 'X', 'withdrawn': ''}, {'id': 'X', 'withdrawn': 'arbitrary'}, {'withdrawn': '2026-01-01'}, None):
            with self.subTest(item=item):
                result = audit_distribution('torch', '2.15.0+cpu',
                                            lambda url: {'vulnerabilities': [item]})
                self.assertEqual(result['status'], 'error')

    def test_required_cpu_build_missing_wrong_or_ambiguous_fails_closed(self):
        def dist(version):
            return SimpleNamespace(metadata={'Name': 'Torch'}, version=version)
        for versions, code in (([], 1), (['2.15.0'], 1), (['2.15.0+other'], 1),
                               (['2.15.0+cpu', '2.15.0+other'], 1),
                               (['2.15.0+cpu', '2.15.0'], 1),
                               (['2.15.0+cpu', '2.15.0+cpu'], 1), (['2.15.0+cpu'], 0)):
            with self.subTest(versions=versions):
                stream = io.StringIO()
                with patch('scripts.audit_dependency_versions.importlib.metadata.distributions',
                           return_value=[dist(version) for version in versions]), patch(
                           'scripts.audit_dependency_versions.audit_distribution',
                           return_value={'status': 'no_public_advisories'}), redirect_stdout(stream):
                    self.assertEqual(main(['--require-local', 'torch==2.15.0+cpu']), code)
                report = json.loads(stream.getvalue())
                self.assertEqual(bool(report['missing_or_ambiguous_required_builds']), bool(code))

    def test_empty_advisories_preserve_exact_installed_version(self):
        result = audit_distribution('torch', '2.15.0+cpu', lambda url: {'vulnerabilities': []})
        self.assertEqual(result['installed_version'], '2.15.0+cpu')
        self.assertEqual(result['status'], 'no_public_advisories')


class DependencyManifestTests(unittest.TestCase):
    @staticmethod
    def _pins(lines):
        pins = {}
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            requirement = Requirement(line)
            pins[requirement.name.lower()] = str(requirement.specifier)
        return pins

    def test_runtime_and_packaging_pins_match_lock(self):
        root = Path(__file__).resolve().parents[1]
        lock = self._pins((root / "requirements.lock").read_text().splitlines())
        runtime = self._pins((root / "requirements.txt").read_text().splitlines())
        project = self._pins(tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"])
        for manifest in (runtime, project):
            for name, spec in manifest.items():
                with self.subTest(name=name):
                    self.assertEqual(lock.get(name), spec)

    def test_unpatched_image_parser_not_required_by_manifests(self):
        root = Path(__file__).resolve().parents[1]
        lock = self._pins((root / "requirements.lock").read_text().splitlines())
        # The synthetic viewer encodes bounded grayscale PNG directly. Until
        # the Pillow advisory receives a reviewed fix, don't reintroduce it.
        self.assertNotIn("pillow", lock)

    def test_transformers_runtime_closure_is_pinned(self):
        root = Path(__file__).resolve().parents[1]
        lock = self._pins((root / "requirements.lock").read_text().splitlines())
        for name, minimum in (("filelock", "4.3.0"), ("opentelemetry-api", "1.45.2"),
                              ("pypdf", "7.2.0"), ("transformers", "5.25.0"),
                              ("huggingface-hub", "2.4.0"), ("kernels", "0.19.1"),
                              ("tomlkit", "0.13.3")):
            with self.subTest(name=name):
                self.assertIn(name, lock)
                self.assertTrue(Requirement(name + ">=" + minimum).specifier.contains(lock[name][2:]))

class LocalMLCompatibilityTests(unittest.TestCase):
    def test_installed_local_stack_runs_without_model_downloads(self):
        import importlib.util
        if any(importlib.util.find_spec(name) is None for name in ('torch', 'transformers', 'sentence_transformers')):
            self.skipTest('Optional local ML runtime is absent in the lightweight profile')
        import numpy as np
        import torch
        from transformers import BertConfig, BertModel
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer.modules import BoW
        from rag import embedder
        from unittest.mock import patch
        self.assertTrue(torch.equal(torch.tensor([1, 2]) + torch.tensor([3, 4]), torch.tensor([4, 6])))
        # Random tiny synthetic model checks API compatibility, not medical quality.
        bert = BertModel(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                                    num_attention_heads=2, intermediate_size=32))
        with torch.no_grad():
            result = bert(input_ids=torch.tensor([[1, 2, 3]]))
        self.assertEqual(tuple(result.last_hidden_state.shape), (1, 3, 16))
        local = SentenceTransformer(modules=[BoW(['synthetic', 'local', 'tensor'])], device='cpu')
        with patch.object(embedder, '_MODEL', local):
            vectors = embedder.embed_texts(['synthetic local', 'tensor'], 'unused-no-download')
        self.assertEqual(vectors.shape, (2, 3))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-6)
