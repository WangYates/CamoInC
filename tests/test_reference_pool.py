import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


class ReferencePoolTests(unittest.TestCase):
    def prepare(self, root, names):
        for directory in ['Imgs', 'GT']:
            (root / directory).mkdir(parents=True)
        for name in names:
            Image.new('RGB', (16, 16), 'red').save(root / 'Imgs' / (name + '.jpg'))
            Image.new('L', (16, 16), 255).save(root / 'GT' / (name + '.png'))

    def run_helper(self, root, stems):
        self.prepare(root / 'train', ['keep', 'unused', 'unused2', 'unused3', 'target_CAMO'])
        for dataset in ['CHAMELEON', 'CAMO', 'COD10K', 'NC4K']:
            self.prepare(root / 'test' / dataset, ['target_' + dataset])
        listing = root / 'stems.txt'
        listing.write_text(stems)
        return subprocess.run(
            [sys.executable, str(ROOT / 'tools/prepare_reference_pool.py'),
             '--ref-root', str(root / 'train'), '--test-root', str(root / 'test'),
             '--reference-list', str(listing), '--destination', str(root / 'clean')],
            capture_output=True, text=True, timeout=90)

    def test_manifest_selection_and_local_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_helper(root, 'keep\n')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual([p.name for p in (root / 'clean/Imgs').iterdir()], ['keep.jpg'])
            self.assertTrue((root / 'clean/Imgs/keep.jpg').is_symlink())
            report = json.loads((root / 'clean/reference_audit.json').read_text())
            self.assertEqual(report['retained_pairs'], 1)
            self.assertEqual(report['excluded'][0]['name'], 'target_CAMO')

    def test_missing_reference_rejected_before_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_helper(root, 'missing\n')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Required references missing', result.stderr)
            self.assertFalse((root / 'clean').exists())

    def test_test_image_cannot_be_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_helper(root, 'target_CAMO\n')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('overlapping tests', result.stderr)
            self.assertFalse((root / 'clean').exists())


if __name__ == '__main__':
    unittest.main()
