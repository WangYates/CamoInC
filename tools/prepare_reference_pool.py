"""Create a separate symlink index excluding test-set stem collisions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camoinc.core import CamoDataset


def pixel_hash(path):
    with Image.open(path) as image:
        return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref-root', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--reference-list', type=Path,
                        help='Optional text file containing one reference image stem per line')
    args = parser.parse_args()
    if args.destination.exists():
        raise ValueError('Destination must be new; source data are never modified')
    targets = {}
    ref_pairs = None
    for name in ['CHAMELEON', 'CAMO', 'COD10K', 'NC4K']:
        dataset = CamoDataset(str(args.test_root / name), 5, ref_data_root=str(args.ref_root))
        targets.update({image.stem: (image, mask) for image, mask in dataset.img_metadata})
        ref_pairs = dataset.ref_metadata
    excluded = []
    accepted = []
    for image, mask in ref_pairs:
        if image.stem in targets:
            target, gt = targets[image.stem]
            excluded.append({'name': image.stem,
                             'image_pixels_identical': pixel_hash(image) == pixel_hash(target),
                             'mask_pixels_identical': pixel_hash(mask) == pixel_hash(gt),
                             'reference_image': str(image), 'target_image': str(target)})
        else:
            accepted.append((image, mask))
    if args.reference_list is not None:
        requested = args.reference_list.read_text().splitlines()
        if not requested or any(not name.strip() for name in requested):
            raise ValueError('Reference list must contain nonempty stems')
        if len(set(requested)) != len(requested):
            raise ValueError('Reference list contains duplicate stems')
        requested = set(requested)
        missing = requested - {image.stem for image, _ in accepted}
        if missing:
            raise ValueError(f'Required references missing or overlapping tests: {sorted(missing)[:5]}')
        accepted = [(image, mask) for image, mask in accepted if image.stem in requested]
        if len(accepted) != len(requested):
            raise ValueError('Source contains duplicate reference stems')
    for directory in ['Imgs', 'GT']:
        (args.destination / directory).mkdir(parents=True, exist_ok=False)
    for image, mask in accepted:
        (args.destination / 'Imgs' / image.name).symlink_to(image.resolve())
        (args.destination / 'GT' / mask.name).symlink_to(mask.resolve())
    report = {'original_pairs': len(ref_pairs), 'retained_pairs': len(accepted),
              'excluded': excluded, 'destination': str(args.destination.resolve()),
              'scope': 'Cross-dataset stem collisions; matching pairs pixel-verified. Not exhaustive content deduplication.'}
    (args.destination / 'reference_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
