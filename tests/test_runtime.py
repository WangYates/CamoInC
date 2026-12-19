import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from camoinc.runtime import core, ordered_global_features, validate_dataset


class DummyEncoder:
    def get_intermediate_layers(self, x, n=1, reshape=True):
        return [x]


class RuntimeTests(unittest.TestCase):
    def test_mixed_cache_keeps_image_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = []
            for index, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
                path = root / f'{index}.png'
                Image.new('RGB', (16, 16), color).save(path)
                pairs.append((path, path))
            args = SimpleNamespace(global_ref_image_size=16, global_ref_batch_size=8,
                                   global_ref_cache_dir=str(root / 'cache'), model_size='small', device='cpu')
            model = SimpleNamespace(encoder=DummyEncoder())
            cold = core.compute_dino_global_features(model, pairs, args)
            warm = ordered_global_features(model, pairs, args)
            core.global_feature_cache_path(args, pairs[0][0]).unlink()
            core.global_feature_cache_path(args, pairs[2][0]).unlink()
            mixed = ordered_global_features(model, pairs, args)
            np.testing.assert_array_equal(cold, warm)
            np.testing.assert_array_equal(cold, mixed)

    def test_mmr_first_is_most_relevant_and_unique(self):
        dataset = core.CamoDataset.__new__(core.CamoDataset)
        dataset.shots = 3
        dataset.global_ref_pool_size = 4
        dataset.global_ref_mmr_lambda = .7
        features = np.array([[1, 0], [.99, .1], [.8, .6], [0, 1]], dtype=np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        selected = dataset._select_dino_global_mmr(list(range(4)), features, features[:, 0])
        self.assertEqual(selected[0], 0)
        self.assertEqual(len(set(selected)), 3)

    def test_tiny_mask_preserved(self):
        mask = torch.zeros(1, 1, 64, 64)
        mask[0, 0, 1, 1] = 1
        self.assertGreater(core.downsample_mask(mask, 4, 4).sum().item(), 0)

    def test_empty_mask_is_finite(self):
        mask = core.downsample_mask(torch.zeros(1, 1, 64, 64), 4, 4)
        self.assertEqual(mask.sum().item(), 0)

    def test_same_target_reference_root_rejected(self):
        args = SimpleNamespace(data_root='same', ref_data_root='same')
        with self.assertRaisesRegex(ValueError, 'separate'):
            validate_dataset(args)

    def test_prediction_preserves_requested_size(self):
        image = core.prediction_to_image(torch.ones(4, 4, dtype=torch.bool), (31, 23))
        self.assertEqual(image.size, (31, 23))
        self.assertTrue((np.asarray(image) == 255).all())

    def test_config_excludes_experimental_modules(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'configs').glob('*.json'):
            config = json.loads(path.read_text())
            self.assertFalse(config.get('use_rwcd', False))
            self.assertEqual(config.get('correspondence_mode', 'original'), 'original')
            self.assertEqual(config['shots'], 5)


if __name__ == '__main__':
    unittest.main()
