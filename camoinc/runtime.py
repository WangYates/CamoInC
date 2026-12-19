"""I/O fixes around the unchanged experimental implementation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import core


def cache_namespace(weights, repo):
    checkpoint = Path(weights).resolve()
    stat = checkpoint.stat()
    identity = [str(checkpoint), stat.st_size, stat.st_mtime_ns, str(Path(repo).resolve()), "ordered-v1"]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]


@torch.no_grad()
def ordered_global_features(model, pairs, args):
    """Keep each descriptor at its image index for cold/warm/mixed caches."""
    transform = core.build_transform(args.global_ref_image_size)
    features = [None] * len(pairs)
    pending = []

    def flush():
        if not pending:
            return
        batch = torch.stack([item[2] for item in pending]).to(args.device)
        fmap = model.encoder.get_intermediate_layers(batch, n=1, reshape=True)[0]
        vectors = F.normalize(fmap.mean(dim=(2, 3)), dim=1).cpu().numpy().astype(np.float32)
        for (index, path, _), vector in zip(pending, vectors):
            features[index] = vector
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vector)
        pending.clear()

    for index, (image_path, _) in enumerate(pairs):
        path = core.global_feature_cache_path(args, image_path)
        if path.is_file():
            vector = np.load(path, allow_pickle=False)
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError(f"Invalid cached descriptor: {path}")
            features[index] = vector.astype(np.float32)
        else:
            with Image.open(image_path) as image:
                pending.append((index, path, transform(image.convert("RGB"))))
            if len(pending) >= args.global_ref_batch_size:
                flush()
    flush()
    if not features:
        raise ValueError("No images for descriptor extraction")
    return np.stack(features)


def install_io_fixes():
    core.compute_dino_global_features = ordered_global_features


def validate_dataset(args):
    if Path(args.data_root).resolve() == Path(args.ref_data_root).resolve():
        raise ValueError("Target and reference roots must be separate")
    dataset = core.CamoDataset(args.data_root, args.shots, args.split,
                               args.ref_data_root, args.ref_selection)
    targets = {image.stem for image, _ in dataset.img_metadata}
    references = {image.stem for image, _ in dataset.ref_metadata}
    overlap = targets & references
    if overlap:
        raise ValueError(f"Target/reference filename overlap: {sorted(overlap)[:5]}")
    return {"target_pairs": len(dataset), "reference_pairs": len(dataset.ref_metadata),
            "filename_overlap": 0,
            "note": "Filename check only, not a content-level duplicate audit; legacy loader excludes empty masks."}
