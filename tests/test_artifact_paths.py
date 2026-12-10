"""Run discovery and historical references after archive relocation."""
import json
from pathlib import Path
import tempfile
import unittest
from artifact_paths import run_paths, historical_path
from config import ROOT

class ArtifactPathTests(unittest.TestCase):
    def test_active_and_archived_runs(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            root=Path(temporary)
            (root/'models/current').mkdir(parents=True)
            (root/'archive/verification/models/check').mkdir(parents=True)
            self.assertEqual(run_paths(root,'current')[0],root/'models/current')
            self.assertEqual(run_paths(root,'check')[1],root/'archive/verification/evaluations/check')
            self.assertEqual(run_paths(root,'new')[0],root/'models/new')
            (root/'models/check').mkdir()
            with self.assertRaisesRegex(ValueError,'Ambiguous'):
                run_paths(root,'check')

    def test_every_historical_file_resolves(self):
        manifest=ROOT/'archive/relocation_manifest.json'
        if not manifest.exists(): self.skipTest('Archive not included')
        for record in json.loads(manifest.read_text())['files']:
            self.assertEqual(historical_path(ROOT,record['old']),ROOT/record['new'])
            self.assertTrue(historical_path(ROOT,record['old']).is_file())
