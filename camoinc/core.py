

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from py_sod_metrics import Emeasure, Fmeasure, MAE, Smeasure, WeightedFmeasure
from sklearn.cluster import AgglomerativeClustering
from torch.utils.data import DataLoader, Dataset
try:
    from torchvision import transforms
    from torchvision.transforms.functional import normalize
except Exception as exc:  # pragma: no cover - environment fallback
    print(f"torchvision import failed, using local transform fallback: {exc}")

    class _Compose:
        def __init__(self, steps: list) -> None:
            self.transforms = steps

        def __call__(self, image):
            out = image
            for step in self.transforms:
                out = step(out)
            return out

    class _Resize:
        def __init__(self, size: int | tuple[int, int]) -> None:
            self.size = size

        def __call__(self, image: Image.Image) -> Image.Image:
            if isinstance(self.size, int):
                size_hw = (self.size, self.size)
            else:
                size_hw = tuple(self.size)
            return image.resize((size_hw[1], size_hw[0]), resample=Image.BILINEAR)

    class _ToTensor:
        def __call__(self, image: Image.Image) -> torch.Tensor:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[..., None]
            return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    class _Normalize:
        def __init__(self, mean: list[float], std: list[float]) -> None:
            self.mean = mean
            self.std = std

        def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
            return normalize(tensor, self.mean, self.std)

    class _TransformsFallback:
        Compose = _Compose
        Resize = _Resize
        ToTensor = _ToTensor
        Normalize = _Normalize

    def normalize(tensor: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
        mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        return (tensor - mean_t) / std_t.clamp_min(1e-6)

    transforms = _TransformsFallback()
from tqdm import tqdm


HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
}

DEFAULT_WEIGHTS = {
    "small": "pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CamoInC: Training-Free In-Context Camouflaged Object Detection"
    )
    parser.add_argument("--dataset", default="camo", choices=["camo"])
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--ref-data-root", default=None)
    parser.add_argument("--ref-selection", default="random", choices=["random", "hist", "dino_global", "dino_global_mmr"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--shots", default=1, type=int)

    parser.add_argument("--model-size", default="large", choices=["small", "base", "large"])
    parser.add_argument("--weights-path", default=None)
    parser.add_argument(
        "--dinov3-repo",
        default=os.environ.get("DINOV3_REPO"),
        help=(
            "Local facebookresearch/dinov3 repo path. Use this in offline servers "
            "to avoid torch.hub downloading code from GitHub."
        ),
    )
    parser.add_argument("--image-size", default=1024, type=int)
    parser.add_argument("--svd-comps", default=500, type=int)
    parser.add_argument("--tau", default=0.6, type=float)
    parser.add_argument("--merge-thresh", default=0.2, type=float)
    parser.add_argument("--pred-output", default="binary", choices=["binary", "cluster-soft"])
    parser.add_argument("--refine-mode", default="none", choices=["none", "gaussian", "erode_gaussian"],
                        help="Classical output-mask refinement applied before saving/evaluation.")
    parser.add_argument("--refine-morph-size", default=3, type=int,
                        help="Odd morphology window size used by erode_gaussian refinement.")
    parser.add_argument("--refine-blur-radius", default=0.0, type=float,
                        help="Gaussian blur radius used by gaussian/erode_gaussian refinement.")
    parser.add_argument("--use-env-suppression", action="store_true",
                        help="Use reference local/hard background prototypes to suppress background-like clusters.")
    parser.add_argument("--candidate-mode", default="bidirectional", choices=["forward", "bidirectional"],
                        help="Component-ablation switch for candidate localization.")
    parser.add_argument("--aggregation-mode", default="cluster", choices=["candidate", "cluster"],
                        help="Component-ablation switch for final aggregation.")
    parser.add_argument("--use-env-in-candidate", action="store_true",
                        help="Use foreground-minus-environment evidence for the forward candidate map.")
    parser.add_argument("--env-bg-alpha", default=0.5, type=float,
                        help="Blend weight for local ring background versus hard background.")
    parser.add_argument("--env-bg-lambda", default=0.35, type=float,
                        help="Background suppression strength in cluster aggregation.")
    parser.add_argument("--env-ring-radius", default=2, type=int,
                        help="Feature-grid radius for reference local background ring.")
    parser.add_argument("--hard-bg-ratio", default=0.1, type=float,
                        help="Ratio of background patches used as hard background prototype.")
    parser.add_argument("--global-ref-image-size", default=224, type=int,
                        help="Image size for DINOv3 global reference retrieval.")
    parser.add_argument("--global-ref-batch-size", default=16, type=int,
                        help="Batch size for DINOv3 global reference retrieval feature extraction.")
    parser.add_argument("--global-ref-cache-dir", default="cache/dino_global",
                        help="Cache directory for DINOv3 global retrieval features.")
    parser.add_argument("--global-ref-pool-size", default=24, type=int,
                        help="Candidate pool size used by dino_global_mmr reference selection.")
    parser.add_argument("--global-ref-mmr-lambda", default=0.7, type=float,
                        help="Target-similarity weight for dino_global_mmr. Lower values increase diversity.")
    parser.add_argument("--use_rwcd", action="store_true",
                        help="Use reference-weighted contrast directions for forward evidence.")
    parser.add_argument("--rwcd_direction_type", default="ring_hard", choices=["ring_hard", "fused_env"])
    parser.add_argument("--rwcd_lambda_ring", default=0.5, type=float)
    parser.add_argument("--rwcd_lambda_hard", default=0.5, type=float)
    parser.add_argument("--rwcd_lambda_env", default=0.5, type=float)
    parser.add_argument("--rwcd_weight_mode", default="relevance_sep",
                        choices=["uniform", "relevance", "relevance_sep"])
    parser.add_argument("--rwcd_mu_sep", default=0.5, type=float)
    parser.add_argument("--rwcd_temperature", default=0.1, type=float)
    parser.add_argument("--rwcd_sep_norm", default="zscore", choices=["none", "zscore", "minmax"])
    parser.add_argument("--correspondence_mode", default="original",
                        choices=["original", "cycle", "cycle_weighted"])
    parser.add_argument("--cycle_radius", default=0.03, type=float)
    parser.add_argument("--cycle_vote_threshold", default=0.5, type=float)
    parser.add_argument("--matching_chunk_size", default=512, type=int)
    parser.add_argument("--cluster_evidence_mode", default="original", choices=["original", "rwcd"])
    parser.add_argument("--save_module_diagnostics", action="store_true")
    parser.add_argument("--save_module_visualizations", action="store_true")

    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--resume-output-dir", default=None,
                        help="Existing output directory to resume. If set, no timestamped directory is created.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip inference for masks that already exist in the output directory.")
    parser.add_argument("--exp-name", default="insid3-camo")
    parser.add_argument("--experiment-note", default="baseline_insid3",
                        help="Short note written to results_log files.")
    parser.add_argument("--results-log", default="results_log",
                        help="Log path prefix. Writes <prefix>.csv and <prefix>.md.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--max-samples", default=None, type=int,
                        help="Optional smoke-test limit over target samples.")
    parser.add_argument("--log-ref-paths", action="store_true",
                        help="Write selected target/reference paths for each evaluated sample.")
    args = parser.parse_args()
    validate_module_args(args)
    return args


def validate_module_args(args: argparse.Namespace) -> None:
    """Validate RWCD/CCC combinations before any inference side effects."""
    if args.rwcd_temperature <= 0:
        raise ValueError("--rwcd_temperature must be > 0")
    if args.matching_chunk_size <= 0:
        raise ValueError("--matching_chunk_size must be > 0")
    if args.cycle_radius < 0:
        raise ValueError("--cycle_radius must be >= 0")
    if not 0 <= args.cycle_vote_threshold <= 1:
        raise ValueError("--cycle_vote_threshold must be in [0, 1]")
    if args.cluster_evidence_mode == "rwcd" and not args.use_rwcd:
        raise ValueError("--cluster_evidence_mode rwcd requires --use_rwcd")
    if args.correspondence_mode == "cycle_weighted" and not args.use_rwcd:
        raise ValueError("--correspondence_mode cycle_weighted requires --use_rwcd")


class CamoDataset(Dataset):
    IMAGE_DIR_NAMES = {"image", "images", "img", "imgs", "jpegimages"}
    MASK_DIR_NAMES = {"gt", "gts", "mask", "masks", "groundtruth", "ground_truth"}
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

    def __init__(
        self,
        data_root: str,
        shots: int,
        split: str = "test",
        ref_data_root: str | None = None,
        ref_selection: str = "random",
        global_ref_pool_size: int = 24,
        global_ref_mmr_lambda: float = 0.7,
    ) -> None:
        self.shots = shots
        self.split = split.lower()
        self.base_path = self._resolve_camo_path(data_root)
        self.ref_base_path = self._resolve_camo_path(ref_data_root) if ref_data_root else self.base_path
        self.ref_selection = ref_selection
        self.global_ref_pool_size = global_ref_pool_size
        self.global_ref_mmr_lambda = global_ref_mmr_lambda
        self.class_ids = range(1)

        self.img_metadata = self._build_img_metadata(self.base_path)
        self.ref_metadata = self._build_img_metadata(self.ref_base_path)
        if len(self.ref_metadata) < self.shots:
            raise ValueError(
                f"CAMO needs at least {self.shots} reference image/mask pairs, "
                f"found {len(self.ref_metadata)} in {self.ref_base_path}"
            )
        if self.ref_base_path == self.base_path and len(self.img_metadata) <= self.shots:
            raise ValueError(
                f"CAMO needs at least {self.shots + 1} image/mask pairs when target "
                f"and reference roots are the same, found {len(self.img_metadata)}"
            )

        self.ref_histograms = self._build_ref_histograms() if ref_selection == "hist" else None
        self.img_global_features = None
        self.ref_global_features = None

    def __len__(self) -> int:
        return len(self.img_metadata)

    def __getitem__(self, idx: int) -> dict:
        tgt_pair, ref_pairs = self._sample_episode(idx)
        tgt_img = Image.open(tgt_pair[0]).convert("RGB")
        tgt_mask = self._read_mask(tgt_pair[1])
        ref_imgs = [Image.open(img_path).convert("RGB") for img_path, _ in ref_pairs]
        ref_masks = [self._read_mask(mask_path) for _, mask_path in ref_pairs]
        reference_info = self._build_reference_info(idx, tgt_pair, ref_pairs)

        return {
            "tgt_img": tgt_img,
            "tgt_mask": tgt_mask.float(),
            "ref_imgs": ref_imgs,
            "ref_masks": ref_masks,
            "class_id": torch.tensor(0),
            "tgt_name": tgt_pair[0].stem,
            "tgt_path": str(tgt_pair[0]),
            "ref_paths": [str(pair[0]) for pair in ref_pairs],
            "reference_info": reference_info,
        }

    def _sample_episode(self, idx: int) -> tuple[tuple[Path, Path], list[tuple[Path, Path]]]:
        tgt_pair = self.img_metadata[idx % len(self.img_metadata)]
        candidates = [i for i, pair in enumerate(self.ref_metadata) if pair != tgt_pair]

        if self.ref_selection == "hist":
            tgt_hist = self._image_histogram(tgt_pair[0])
            candidate_hists = self.ref_histograms[candidates]
            distances = ((candidate_hists - tgt_hist[None]) ** 2).sum(axis=1)
            ref_indices = np.array(candidates)[np.argsort(distances)[: self.shots]]
        elif self.ref_selection in {"dino_global", "dino_global_mmr"}:
            if self.img_global_features is None or self.ref_global_features is None:
                raise RuntimeError("dino_global reference selection requires precomputed global features.")
            tgt_feat = self.img_global_features[idx % len(self.img_metadata)]
            candidate_feats = self.ref_global_features[candidates]
            sims = candidate_feats @ tgt_feat
            if self.ref_selection == "dino_global_mmr":
                ref_indices = self._select_dino_global_mmr(candidates, candidate_feats, sims)
            else:
                ref_indices = np.array(candidates)[np.argsort(-sims)[: self.shots]]
        else:
            ref_indices = np.random.choice(candidates, self.shots, replace=False)

        return tgt_pair, [self.ref_metadata[int(i)] for i in ref_indices]

    def set_global_features(self, img_features: np.ndarray, ref_features: np.ndarray) -> None:
        self.img_global_features = img_features.astype(np.float32)
        self.ref_global_features = ref_features.astype(np.float32)

    def _build_reference_info(
        self,
        idx: int,
        tgt_pair: tuple[Path, Path],
        ref_pairs: list[tuple[Path, Path]],
    ) -> dict:
        """Return pure relevance, rank, and optional MMR score for selected references."""
        ref_names = [pair[0].stem for pair in ref_pairs]
        info = {
            "target_name": tgt_pair[0].stem,
            "reference_names": ref_names,
            "retrieval_rank": [],
            "reference_relevance": [],
            "mmr_scores": [],
        }
        if self.img_global_features is None or self.ref_global_features is None:
            return info
        tgt_idx = idx % len(self.img_metadata)
        tgt_feat = self.img_global_features[tgt_idx]
        candidates = [i for i, pair in enumerate(self.ref_metadata) if pair != tgt_pair]
        candidate_feats = self.ref_global_features[candidates]
        sims = candidate_feats @ tgt_feat
        rank_order = np.argsort(-sims)
        rank_by_ref = {int(candidates[int(local)]): int(rank) + 1 for rank, local in enumerate(rank_order)}
        ref_index_by_path = {str(pair[0]): i for i, pair in enumerate(self.ref_metadata)}
        for ref_pair in ref_pairs:
            ref_idx = ref_index_by_path.get(str(ref_pair[0]))
            if ref_idx is None or ref_idx not in candidates:
                info["retrieval_rank"].append(None)
                info["reference_relevance"].append(0.0)
                continue
            local_idx = candidates.index(ref_idx)
            info["retrieval_rank"].append(rank_by_ref.get(ref_idx))
            info["reference_relevance"].append(float(sims[local_idx]))

        if self.ref_selection == "dino_global_mmr":
            mmr_by_ref = self._replay_mmr_scores(candidates, candidate_feats, sims)
            info["mmr_scores"] = [mmr_by_ref.get(ref_index_by_path.get(str(pair[0])), None) for pair in ref_pairs]
        return info

    def _replay_mmr_scores(
        self,
        candidates: list[int],
        candidate_feats: np.ndarray,
        sims_to_target: np.ndarray,
    ) -> dict[int, float]:
        """Replay greedy MMR selection to expose selected-reference objective values."""
        pool_size = min(len(candidates), max(self.shots, self.global_ref_pool_size))
        pool_local = np.argsort(-sims_to_target)[:pool_size]
        selected_local = [int(pool_local[0])]
        scores = {int(candidates[selected_local[0]]): float(sims_to_target[selected_local[0]])}
        lambda_t = float(np.clip(self.global_ref_mmr_lambda, 0.0, 1.0))
        while len(selected_local) < self.shots and len(selected_local) < len(pool_local):
            remaining = [int(i) for i in pool_local if int(i) not in selected_local]
            selected_feats = candidate_feats[selected_local]
            remaining_feats = candidate_feats[remaining]
            redundancy = remaining_feats @ selected_feats.T
            max_redundancy = redundancy.max(axis=1)
            mmr_score = lambda_t * sims_to_target[remaining] - (1.0 - lambda_t) * max_redundancy
            best_pos = int(np.argmax(mmr_score))
            best_local = remaining[best_pos]
            selected_local.append(best_local)
            scores[int(candidates[best_local])] = float(mmr_score[best_pos])
        return scores

    def _select_dino_global_mmr(
        self,
        candidates: list[int],
        candidate_feats: np.ndarray,
        sims_to_target: np.ndarray,
    ) -> np.ndarray:
        pool_size = min(len(candidates), max(self.shots, self.global_ref_pool_size))
        pool_local = np.argsort(-sims_to_target)[:pool_size]
        selected_local = [int(pool_local[0])]

        lambda_t = float(np.clip(self.global_ref_mmr_lambda, 0.0, 1.0))
        while len(selected_local) < self.shots and len(selected_local) < len(pool_local):
            remaining = [int(i) for i in pool_local if int(i) not in selected_local]
            selected_feats = candidate_feats[selected_local]
            remaining_feats = candidate_feats[remaining]
            redundancy = remaining_feats @ selected_feats.T
            max_redundancy = redundancy.max(axis=1)
            mmr_score = lambda_t * sims_to_target[remaining] - (1.0 - lambda_t) * max_redundancy
            selected_local.append(remaining[int(np.argmax(mmr_score))])

        return np.array(candidates)[selected_local]

    def _build_img_metadata(self, base_path: Path) -> list[tuple[Path, Path]]:
        if not base_path.exists():
            raise FileNotFoundError(f"CAMO path does not exist: {base_path}")

        image_dirs = self._prefer_split_dirs(self._find_named_dirs(base_path, self.IMAGE_DIR_NAMES))
        mask_dirs = self._prefer_split_dirs(self._find_named_dirs(base_path, self.MASK_DIR_NAMES))

        image_by_stem: dict[str, Path] = {}
        for image_dir in image_dirs:
            for image_path in self._iter_files(image_dir, self.IMAGE_EXTS):
                image_by_stem.setdefault(image_path.stem, image_path)

        pairs = []
        for mask_dir in mask_dirs:
            for mask_path in self._iter_files(mask_dir, self.MASK_EXTS):
                image_path = self._match_image(mask_path, image_by_stem)
                if image_path is not None and self._read_mask(mask_path).count_nonzero() > 0:
                    pairs.append((image_path, mask_path))

        pairs = sorted(set(pairs), key=lambda pair: str(pair[0]))
        if not pairs:
            raise FileNotFoundError(
                "No CAMO image/mask pairs found. Expected directories named like "
                f"Images/GT, Imgs/GT, or images/masks under {base_path}."
            )
        return pairs

    @classmethod
    def _resolve_camo_path(cls, root: str) -> Path:
        data_root = Path(root)
        if data_root.name.lower() == "camo":
            return data_root
        if data_root.name.lower() in cls.IMAGE_DIR_NAMES | cls.MASK_DIR_NAMES:
            return data_root.parent
        if (data_root / "CAMO").exists():
            return data_root / "CAMO"
        return data_root

    @staticmethod
    def _read_mask(mask_path: Path) -> torch.Tensor:
        mask = torch.tensor(np.array(Image.open(mask_path).convert("L")))
        return mask >= 128

    @staticmethod
    def _find_named_dirs(base_path: Path, names: set[str]) -> list[Path]:
        return sorted(path for path in base_path.rglob("*") if path.is_dir() and path.name.lower() in names)

    def _prefer_split_dirs(self, dirs: list[Path]) -> list[Path]:
        split_dirs = [path for path in dirs if self.split in str(path).lower()]
        return split_dirs or dirs

    @staticmethod
    def _iter_files(directory: Path, exts: set[str]) -> list[Path]:
        return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in exts)

    @staticmethod
    def _match_image(mask_path: Path, image_by_stem: dict[str, Path]) -> Path | None:
        stems = [mask_path.stem]
        for suffix in ("_gt", "-gt", "_mask", "-mask", "_segmentation"):
            if mask_path.stem.lower().endswith(suffix):
                stems.append(mask_path.stem[: -len(suffix)])
        return next((image_by_stem[stem] for stem in stems if stem in image_by_stem), None)

    def _build_ref_histograms(self) -> np.ndarray:
        return np.stack([self._image_histogram(pair[0]) for pair in self.ref_metadata], axis=0)

    @staticmethod
    def _image_histogram(image_path: Path) -> np.ndarray:
        image = Image.open(image_path).convert("RGB").resize((64, 64))
        arr = np.asarray(image, dtype=np.uint8)
        hist_parts = []
        for channel in range(3):
            hist, _ = np.histogram(arr[..., channel], bins=16, range=(0, 256), density=True)
            hist_parts.append(hist.astype(np.float32))
        hist = np.concatenate(hist_parts)
        return hist / (np.linalg.norm(hist) + 1e-6)


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(size=(image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_image(
    image: str | Image.Image | torch.Tensor,
    transform: transforms.Compose,
    device: torch.device | str,
) -> tuple[torch.Tensor, tuple[int, int]]:
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
        orig_size = (image.height, image.width)
        image_tensor = transform(image).unsqueeze(0)
    elif isinstance(image, torch.Tensor):
        image_tensor = image.reshape(-1, image.shape[-3], image.shape[-2], image.shape[-1])
        if image_tensor.shape[0] != 1:
            raise ValueError("Tensor image must have shape (C,H,W) or (1,C,H,W)")
        orig_size = (image_tensor.shape[-2], image_tensor.shape[-1])
        image_tensor = F.interpolate(
            image_tensor,
            size=transform.transforms[0].size,
            mode="bilinear",
            align_corners=False,
        )
    else:
        orig_size = (image.height, image.width)
        image_tensor = transform(image).unsqueeze(0)
    return image_tensor.to(device), orig_size


def load_mask(mask: str | Image.Image | torch.Tensor, image_size: int, device: torch.device | str) -> torch.Tensor:
    if isinstance(mask, torch.Tensor):
        mask_tensor = mask.unsqueeze(0) if mask.ndim == 2 else mask
        if mask_tensor.ndim != 3 or mask_tensor.shape[0] != 1:
            raise ValueError("Tensor mask must have shape (H,W) or (1,H,W)")
        mask_tensor = mask_tensor.to(device)
        if mask_tensor.dtype != torch.bool:
            mask_tensor = mask_tensor > 0
    else:
        if isinstance(mask, str):
            mask = Image.open(mask)
        mask_tensor = torch.tensor(np.array(mask) > 0, dtype=torch.bool).unsqueeze(0).to(device)

    return F.interpolate(
        mask_tensor.unsqueeze(0).float(),
        size=(image_size, image_size),
        mode="nearest",
    ).squeeze(0) > 0.5


def downsample_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    down = F.interpolate(mask.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0] > 0.5
    if down.sum() == 0:
        down = F.interpolate(mask.float(), size=(h, w), mode="nearest")[0, 0] > 0.5
    if down.sum() == 0:
        points = torch.argwhere(mask[0, 0] > 0).float()
        if points.numel() > 0:
            center_yx = points.mean(dim=0)
            src_h, src_w = mask.shape[-2:]
            cy = int((center_yx[0] * h / src_h).clamp(0, h - 1).item())
            cx = int((center_yx[1] * w / src_w).clamp(0, w - 1).item())
            down[cy, cx] = True
    return down


def upsample_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return F.interpolate(
        mask[None, None].float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0] > 0.5


def upsample_score(score: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return F.interpolate(
        score[None, None].float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].clamp(0.0, 1.0)


def agglomerative_clustering(x: torch.Tensor, tau: float) -> torch.Tensor:
    similarity = (x @ x.T).clamp(-1, 1)
    distance = (1.0 - similarity).cpu().numpy()
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=float(1.0 - tau),
    )
    labels = clustering.fit_predict(distance)
    return torch.from_numpy(labels).long().to(x.device)


def compute_cluster_prototypes(x: torch.Tensor, labels: torch.Tensor, num_clusters: int) -> torch.Tensor:
    prototypes = []
    for cluster_id in range(num_clusters):
        idx = labels == cluster_id
        mu = x[idx].mean(dim=0) if idx.any() else torch.randn_like(x[0])
        prototypes.append(F.normalize(mu, p=2, dim=0).unsqueeze(0))
    return torch.cat(prototypes, dim=0)


def dilate_binary_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    pooled = F.max_pool2d(
        mask[None, None].float(),
        kernel_size=2 * radius + 1,
        stride=1,
        padding=radius,
    )
    return pooled[0, 0] > 0.5


def safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Return finite L2-normalized tensors while preserving device and dtype."""
    dtype = x.dtype
    x32 = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    norm = x32.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)
    return torch.nan_to_num(x32 / norm, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=dtype)


@dataclass
class ReferencePrototypeBundle:
    """Reference-specific prototype tensors and patch masks.

    Shapes:
        foreground_prototypes: [K, C]
        ring_prototypes: [K, C]
        hard_prototypes: [K, C]
        environment_prototypes: [K, C]
        *_patch_masks: list of K boolean [H, W] masks.
    """

    foreground_prototypes: torch.Tensor
    ring_prototypes: torch.Tensor
    hard_prototypes: torch.Tensor
    environment_prototypes: torch.Tensor
    foreground_patch_masks: list[torch.Tensor]
    ring_patch_masks: list[torch.Tensor]
    hard_patch_masks: list[torch.Tensor]
    fallback_flags: list[list[str]]


def _masked_mean_proto(feat_ref: torch.Tensor, mask: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """Average [C,H,W] features over a boolean [H,W] mask with finite fallback."""
    if mask.any():
        proto = feat_ref[:, mask].mean(dim=1)
    else:
        proto = fallback
    return safe_l2_normalize(proto, dim=0)


def build_reference_prototypes(
    reference_features: torch.Tensor,
    reference_masks: torch.Tensor,
    env_bg_alpha: float,
    env_ring_radius: int,
    hard_bg_ratio: float,
) -> ReferencePrototypeBundle:
    """Build foreground, ring, hard-background, and fused environment prototypes per reference.

    Args:
        reference_features: Debiased reference features with shape [K, C, H, W].
        reference_masks: Reference masks with shape [K, 1, H_img, W_img] or [K, H_img, W_img].

    Returns:
        ReferencePrototypeBundle containing K prototype rows and K patch masks. Empty regions use
        ordered fallbacks and record a readable fallback flag per reference.
    """
    if reference_features.ndim != 4:
        raise ValueError("reference_features must have shape [K,C,H,W]")
    shots, channels, height, width = reference_features.shape
    if reference_masks.ndim == 3:
        reference_masks = reference_masks.unsqueeze(1)

    fg_protos, ring_protos, hard_protos, env_protos = [], [], [], []
    fg_masks, ring_masks, hard_masks, fallback_flags = [], [], [], []
    for shot_idx in range(shots):
        feat_ref = reference_features[shot_idx]
        flags: list[str] = []
        full_mask = torch.ones((height, width), dtype=torch.bool, device=feat_ref.device)
        mask_s = downsample_mask(reference_masks[shot_idx : shot_idx + 1], height, width)
        if not mask_s.any():
            flags.append("foreground_empty_use_full_image")
            mask_s = full_mask.clone()
        bg_all = ~mask_s

        global_proto = safe_l2_normalize(feat_ref.reshape(channels, -1).mean(dim=1), dim=0)
        pf_i = _masked_mean_proto(feat_ref, mask_s, global_proto)

        ring = dilate_binary_mask(mask_s, env_ring_radius) & bg_all
        if not ring.any():
            flags.append("ring_empty_use_background")
            ring = bg_all.clone()
        if not ring.any():
            flags.append("ring_background_empty_use_nonforeground")
            ring = ~mask_s
        if not ring.any():
            flags.append("ring_all_empty_use_full_image")
            ring = full_mask.clone()
        pring_i = _masked_mean_proto(feat_ref, ring, global_proto)

        hard = torch.zeros_like(mask_s)
        bg_feat = feat_ref[:, bg_all]
        if bg_feat.shape[1] > 0:
            scores = torch.einsum("c,cn->n", pf_i.float(), bg_feat.float())
            topk = max(1, int(math.ceil(bg_feat.shape[1] * float(hard_bg_ratio))))
            topk = min(topk, bg_feat.shape[1])
            bg_indices = torch.nonzero(bg_all.reshape(-1), as_tuple=False).squeeze(1)
            selected = bg_indices[torch.topk(scores, k=topk, largest=True).indices]
            hard.reshape(-1)[selected] = True
        else:
            flags.append("hard_background_empty_use_ring")
            hard = ring.clone()
        if not hard.any():
            flags.append("hard_empty_use_ring")
            hard = ring.clone()
        if not hard.any():
            flags.append("hard_ring_empty_use_nonforeground")
            hard = ~mask_s
        if not hard.any():
            flags.append("hard_all_empty_use_full_image")
            hard = full_mask.clone()
        phard_i = _masked_mean_proto(feat_ref, hard, pring_i)

        pe_raw = float(env_bg_alpha) * pring_i.float() + (1.0 - float(env_bg_alpha)) * phard_i.float()
        pe_i = safe_l2_normalize(pe_raw, dim=0).to(dtype=feat_ref.dtype)
        if pe_i.norm() <= 1e-6:
            flags.append("environment_zero_use_zero_suppressed_foreground")
            pe_i = safe_l2_normalize(pf_i.float() * 0.0, dim=0).to(dtype=feat_ref.dtype)

        fg_protos.append(pf_i.unsqueeze(0))
        ring_protos.append(pring_i.unsqueeze(0))
        hard_protos.append(phard_i.unsqueeze(0))
        env_protos.append(pe_i.unsqueeze(0))
        fg_masks.append(mask_s)
        ring_masks.append(ring)
        hard_masks.append(hard)
        fallback_flags.append(flags)

    return ReferencePrototypeBundle(
        foreground_prototypes=torch.cat(fg_protos, dim=0),
        ring_prototypes=torch.cat(ring_protos, dim=0),
        hard_prototypes=torch.cat(hard_protos, dim=0),
        environment_prototypes=torch.cat(env_protos, dim=0),
        foreground_patch_masks=fg_masks,
        ring_patch_masks=ring_masks,
        hard_patch_masks=hard_masks,
        fallback_flags=fallback_flags,
    )


def build_reference_contrast_directions(
    prototypes: ReferencePrototypeBundle,
    direction_type: str,
    lambda_ring: float,
    lambda_hard: float,
    lambda_env: float,
) -> torch.Tensor:
    """Construct per-reference contrast directions c_i with shape [K, C]."""
    pf = prototypes.foreground_prototypes.float()
    if direction_type == "ring_hard":
        raw = pf - float(lambda_ring) * prototypes.ring_prototypes.float() - float(lambda_hard) * prototypes.hard_prototypes.float()
    elif direction_type == "fused_env":
        raw = pf - float(lambda_env) * prototypes.environment_prototypes.float()
    else:
        raise ValueError(f"Unknown RWCD direction type: {direction_type}")
    return safe_l2_normalize(raw, dim=1).to(dtype=prototypes.foreground_prototypes.dtype)


def compute_reference_separability(
    reference_features: torch.Tensor,
    prototypes: ReferencePrototypeBundle,
    contrast_directions: torch.Tensor,
    sep_norm: str = "zscore",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute raw and normalized foreground-vs-negative separability per reference.

    Args:
        reference_features: Debiased reference features [K, C, H, W].
        contrast_directions: Reference-specific directions [K, C].

    Returns:
        raw_sep and normalized_sep, both [K].
    """
    seps = []
    for shot_idx in range(reference_features.shape[0]):
        feat = reference_features[shot_idx].reshape(reference_features.shape[1], -1).T.float()
        c_i = contrast_directions[shot_idx].float()
        fg = prototypes.foreground_patch_masks[shot_idx].reshape(-1)
        neg = (prototypes.ring_patch_masks[shot_idx] | prototypes.hard_patch_masks[shot_idx]).reshape(-1)
        if not neg.any():
            neg = ~fg
        if not neg.any():
            neg = torch.ones_like(fg)
        fg_score = (feat[fg] @ c_i).mean() if fg.any() else torch.tensor(0.0, device=feat.device)
        neg_score = (feat[neg] @ c_i).mean() if neg.any() else torch.tensor(0.0, device=feat.device)
        seps.append((fg_score - neg_score).reshape(1))
    raw = torch.cat(seps, dim=0)
    if sep_norm == "none" or raw.numel() == 1:
        normed = torch.zeros_like(raw) if raw.numel() == 1 else raw
    elif sep_norm == "zscore":
        std = raw.std(unbiased=False)
        normed = torch.zeros_like(raw) if std <= 1e-6 or not torch.isfinite(std) else (raw - raw.mean()) / (std + 1e-6)
    elif sep_norm == "minmax":
        span = raw.max() - raw.min()
        normed = torch.zeros_like(raw) if span <= 1e-6 or not torch.isfinite(span) else (raw - raw.min()) / (span + 1e-6)
    else:
        raise ValueError(f"Unknown separability normalization: {sep_norm}")
    return torch.nan_to_num(raw), torch.nan_to_num(normed)


def compute_reference_weights(
    relevance: torch.Tensor,
    separability_norm: torch.Tensor,
    weight_mode: str,
    mu_sep: float,
    temperature: float,
) -> torch.Tensor:
    """Compute finite RWCD reference weights with shape [K]."""
    relevance = torch.nan_to_num(relevance.float(), nan=0.0, posinf=0.0, neginf=0.0)
    separability_norm = torch.nan_to_num(separability_norm.float(), nan=0.0, posinf=0.0, neginf=0.0).to(relevance.device)
    k = int(relevance.numel())
    if k <= 0:
        raise ValueError("RWCD requires at least one reference")
    if k == 1 or weight_mode == "uniform":
        return torch.full((k,), 1.0 / k, dtype=torch.float32, device=relevance.device)
    if weight_mode == "relevance":
        logits = relevance
    elif weight_mode == "relevance_sep":
        logits = relevance + float(mu_sep) * separability_norm
    else:
        raise ValueError(f"Unknown RWCD weight mode: {weight_mode}")
    logits = logits / max(float(temperature), 1e-6)
    logits = torch.nan_to_num(logits - logits.max(), nan=0.0, posinf=0.0, neginf=0.0)
    weights = torch.softmax(logits, dim=0)
    if not torch.isfinite(weights).all() or weights.sum() <= 0:
        weights = torch.full((k,), 1.0 / k, dtype=torch.float32, device=relevance.device)
    return weights / weights.sum().clamp_min(1e-6)


def compute_rwcd_response(
    target_features: torch.Tensor,
    contrast_directions: torch.Tensor,
    reference_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute target response by weighting per-reference responses.

    Args:
        target_features: Debiased target patch features [N_t, C].
        contrast_directions: Reference contrast directions [K, C].
        reference_weights: RWCD weights [K].

    Returns:
        Continuous response [N_t].
    """
    responses = target_features.float() @ contrast_directions.float().T
    weighted = responses @ reference_weights.float().to(responses.device)
    return torch.nan_to_num(weighted, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=target_features.dtype)


def compute_bidirectional_nn_chunked(
    reference_features: torch.Tensor,
    target_features: torch.Tensor,
    chunk_size: int,
    target_hw: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Chunked target-reference and reference-target nearest-neighbor matching.

    Args:
        reference_features: L2-normalized reference patches [N_reference, C].
        target_features: L2-normalized target patches [N_target, C].
        chunk_size: Number of query patches per matmul chunk.
        target_hw: Optional (H_t, W_t) for normalized cycle distance.

    Returns:
        Dict with target_to_ref_index [N_t], target_to_ref_similarity [N_t],
        ref_to_target_index [N_r], cycle_target_index [N_t], and optionally
        cycle_distance [N_t]. No full [N_r,N_t] matrix is retained.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    ref = safe_l2_normalize(reference_features.float(), dim=1)
    tgt = safe_l2_normalize(target_features.float(), dim=1)
    device = tgt.device
    n_ref, n_tgt = ref.shape[0], tgt.shape[0]
    target_to_ref_index = torch.empty(n_tgt, dtype=torch.long, device=device)
    target_to_ref_similarity = torch.empty(n_tgt, dtype=torch.float32, device=device)
    ref_t = ref.T.contiguous()
    for start in range(0, n_tgt, chunk_size):
        end = min(start + chunk_size, n_tgt)
        sim = tgt[start:end] @ ref_t
        vals, idx = sim.max(dim=1)
        target_to_ref_index[start:end] = idx
        target_to_ref_similarity[start:end] = vals

    ref_to_target_index = torch.empty(n_ref, dtype=torch.long, device=ref.device)
    tgt_t = tgt.T.contiguous()
    for start in range(0, n_ref, chunk_size):
        end = min(start + chunk_size, n_ref)
        sim = ref[start:end] @ tgt_t
        _, idx = sim.max(dim=1)
        ref_to_target_index[start:end] = idx

    cycle_target_index = ref_to_target_index[target_to_ref_index]
    out = {
        "target_to_ref_index": target_to_ref_index,
        "target_to_ref_similarity": target_to_ref_similarity,
        "ref_to_target_index": ref_to_target_index,
        "cycle_target_index": cycle_target_index,
    }
    if target_hw is not None:
        h_t, w_t = target_hw
        target_idx = torch.arange(n_tgt, device=device)
        row = target_idx // w_t
        col = target_idx % w_t
        row_cycle = cycle_target_index // w_t
        col_cycle = cycle_target_index % w_t
        dy = (row.float() - row_cycle.float()) / max(h_t - 1, 1)
        dx = (col.float() - col_cycle.float()) / max(w_t - 1, 1)
        out["cycle_distance"] = torch.sqrt(dx.square() + dy.square())
    return out


def compute_cycle_consistency(
    reference_features: torch.Tensor,
    target_features: torch.Tensor,
    target_hw: tuple[int, int],
    cycle_radius: float,
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Run true target -> reference -> target cycle consistency for one reference."""
    matches = compute_bidirectional_nn_chunked(reference_features, target_features, chunk_size, target_hw=target_hw)
    cycle_pass = matches["cycle_distance"] <= float(cycle_radius)
    matches["cycle_pass"] = cycle_pass
    return matches


def aggregate_cycle_votes(
    cycle_votes: torch.Tensor,
    mode: str,
    reference_weights: torch.Tensor | None,
    vote_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate cycle-consistent foreground votes.

    Args:
        cycle_votes: Boolean vote matrix [K, N_t].
        mode: "cycle" for majority or "cycle_weighted" for weighted threshold.
        reference_weights: Optional RWCD weights [K].
        vote_threshold: Weighted threshold for cycle_weighted.

    Returns:
        backward_mask_flat [N_t] and vote_score [N_t].
    """
    if cycle_votes.ndim != 2:
        raise ValueError("cycle_votes must have shape [K,N_t]")
    k = cycle_votes.shape[0]
    if mode == "cycle_weighted":
        if reference_weights is None:
            raise ValueError("cycle_weighted requires reference_weights")
        weights = reference_weights.float().to(cycle_votes.device)
        weights = weights / weights.sum().clamp_min(1e-6)
        score = (cycle_votes.float() * weights[:, None]).sum(dim=0)
        return score >= float(vote_threshold), score
    if mode != "cycle":
        raise ValueError(f"Unknown cycle aggregation mode: {mode}")
    score = cycle_votes.float().sum(dim=0)
    return score >= math.ceil(k / 2), score


class INSID3(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        image_size: int = 1024,
        svd_components: int = 500,
        tau: float = 0.6,
        merge_threshold: float = 0.2,
        pred_output: str = "binary",
        use_env_suppression: bool = False,
        candidate_mode: str = "bidirectional",
        aggregation_mode: str = "cluster",
        use_env_in_candidate: bool = False,
        env_bg_alpha: float = 0.5,
        env_bg_lambda: float = 0.35,
        env_ring_radius: int = 2,
        hard_bg_ratio: float = 0.1,
        use_rwcd: bool = False,
        rwcd_direction_type: str = "ring_hard",
        rwcd_lambda_ring: float = 0.5,
        rwcd_lambda_hard: float = 0.5,
        rwcd_lambda_env: float = 0.5,
        rwcd_weight_mode: str = "relevance_sep",
        rwcd_mu_sep: float = 0.5,
        rwcd_temperature: float = 0.1,
        rwcd_sep_norm: str = "zscore",
        correspondence_mode: str = "original",
        cycle_radius: float = 0.03,
        cycle_vote_threshold: float = 0.5,
        matching_chunk_size: int = 512,
        cluster_evidence_mode: str = "original",
        resize_to_orig_size: bool = False,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.device = device
        self.image_size = image_size
        self.svd_components = svd_components
        self.tau = tau
        self.merge_threshold = merge_threshold
        self.pred_output = pred_output
        self.use_env_suppression = use_env_suppression
        self.candidate_mode = candidate_mode
        self.aggregation_mode = aggregation_mode
        self.use_env_in_candidate = use_env_in_candidate
        self.env_bg_alpha = env_bg_alpha
        self.env_bg_lambda = env_bg_lambda
        self.env_ring_radius = env_ring_radius
        self.hard_bg_ratio = hard_bg_ratio
        self.use_rwcd = use_rwcd
        self.rwcd_direction_type = rwcd_direction_type
        self.rwcd_lambda_ring = rwcd_lambda_ring
        self.rwcd_lambda_hard = rwcd_lambda_hard
        self.rwcd_lambda_env = rwcd_lambda_env
        self.rwcd_weight_mode = rwcd_weight_mode
        self.rwcd_mu_sep = rwcd_mu_sep
        self.rwcd_temperature = rwcd_temperature
        self.rwcd_sep_norm = rwcd_sep_norm
        self.correspondence_mode = correspondence_mode
        self.cycle_radius = cycle_radius
        self.cycle_vote_threshold = cycle_vote_threshold
        self.matching_chunk_size = matching_chunk_size
        self.cluster_evidence_mode = cluster_evidence_mode
        self.resize_to_orig_size = resize_to_orig_size
        self.positional_basis = self._build_positional_basis(device)
        self.transform = build_transform(image_size)
        self.last_diagnostics = {}
        self.last_visuals = {}
        self.reset_state()

    def reset_state(self) -> None:
        self.ref_images = None
        self.ref_masks = None
        self.tgt_image = None
        self.orig_tgt_size = None
        self.episode_metadata = {}

    def set_episode_metadata(self, metadata: dict) -> None:
        """Attach per-target reference selection metadata for diagnostics and RWCD relevance."""
        self.episode_metadata = dict(metadata or {})

    def set_reference(self, image: str | Image.Image | torch.Tensor, mask: str | Image.Image | torch.Tensor) -> None:
        img_tensor, _ = load_image(image, self.transform, self.device)
        mask_tensor = load_mask(mask, self.image_size, self.device)
        if self.ref_images is None:
            self.ref_images = img_tensor
            self.ref_masks = mask_tensor
        else:
            self.ref_images = torch.cat([self.ref_images, img_tensor], dim=0)
            self.ref_masks = torch.cat([self.ref_masks, mask_tensor], dim=0)

    def set_target(self, image: str | Image.Image | torch.Tensor) -> None:
        img_tensor, self.orig_tgt_size = load_image(image, self.transform, self.device)
        self.tgt_image = img_tensor

    def segment(self) -> torch.Tensor:
        if self.ref_images is None or self.ref_masks is None or self.tgt_image is None:
            raise RuntimeError("segment() requires reference image(s), reference mask(s), and a target image.")
        pred = self.predict_mask(self.ref_images, self.ref_masks, self.tgt_image)
        self.reset_state()
        return pred

    @torch.no_grad()
    def predict_mask(self, ref_images: torch.Tensor, ref_masks: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        shots = ref_images.shape[0]
        imgs = torch.cat([ref_images, tgt_image], dim=0).unsqueeze(0)

        fmaps = self._extract_features(imgs)
        fmaps_norm = F.normalize(fmaps, p=2, dim=2)
        _, _, channels, height, width = fmaps_norm.shape

        ref_masks = ref_masks.unsqueeze(1)
        feat_tgt = fmaps_norm[:, shots]

        fmaps_debiased = self._debias_features(fmaps_norm)
        feat_refs_deb = fmaps_debiased[:, :shots]
        feat_tgt_deb = fmaps_debiased[:, shots]

        diagnostics: dict = {
            "target_name": self.episode_metadata.get("target_name", ""),
            "selected_reference_names": self.episode_metadata.get("reference_names", []),
            "target_reference_relevance": self.episode_metadata.get("reference_relevance", []),
            "mmr_selection_score": self.episode_metadata.get("mmr_scores", []),
        }
        visuals: dict[str, torch.Tensor] = {}
        rwcd_response_map = None
        rwcd_weights = None

        if self.use_rwcd:
            prototypes = build_reference_prototypes(
                feat_refs_deb[0],
                ref_masks,
                env_bg_alpha=self.env_bg_alpha,
                env_ring_radius=self.env_ring_radius,
                hard_bg_ratio=self.hard_bg_ratio,
            )
            contrast_directions = build_reference_contrast_directions(
                prototypes,
                direction_type=self.rwcd_direction_type,
                lambda_ring=self.rwcd_lambda_ring,
                lambda_hard=self.rwcd_lambda_hard,
                lambda_env=self.rwcd_lambda_env,
            )
            raw_sep, sep_norm = compute_reference_separability(
                feat_refs_deb[0], prototypes, contrast_directions, sep_norm=self.rwcd_sep_norm
            )
            relevance_values = self.episode_metadata.get("reference_relevance", [])
            if len(relevance_values) == shots:
                relevance = torch.tensor(relevance_values, dtype=torch.float32, device=tgt_image.device)
            else:
                relevance = torch.zeros(shots, dtype=torch.float32, device=tgt_image.device)
            rwcd_weights = compute_reference_weights(
                relevance,
                sep_norm,
                weight_mode=self.rwcd_weight_mode,
                mu_sep=self.rwcd_mu_sep,
                temperature=self.rwcd_temperature,
            )
            feat_tgt_deb_flat_for_rwcd = feat_tgt_deb[0].reshape(channels, -1).permute(1, 0)
            rwcd_response = compute_rwcd_response(feat_tgt_deb_flat_for_rwcd, contrast_directions, rwcd_weights)
            rwcd_response_map = rwcd_response.reshape(height, width)
            baseline_pf = safe_l2_normalize(prototypes.foreground_prototypes.float().mean(dim=0), dim=0)
            visuals["baseline_foreground_similarity"] = (
                feat_tgt_deb_flat_for_rwcd.float() @ baseline_pf.to(feat_tgt_deb_flat_for_rwcd.device)
            ).reshape(height, width).detach()
            visuals["rwcd_response"] = rwcd_response_map.detach()
            pf_weighted = safe_l2_normalize(
                (rwcd_weights[:, None].to(prototypes.foreground_prototypes.device) * prototypes.foreground_prototypes.float()).sum(dim=0),
                dim=0,
            ).to(dtype=feat_tgt_deb.dtype)
            pe_weighted = safe_l2_normalize(
                (rwcd_weights[:, None].to(prototypes.environment_prototypes.device) * prototypes.environment_prototypes.float()).sum(dim=0),
                dim=0,
            ).to(dtype=feat_tgt_deb.dtype)
            c_weighted = safe_l2_normalize(
                (rwcd_weights[:, None].to(contrast_directions.device) * contrast_directions.float()).sum(dim=0),
                dim=0,
            ).to(dtype=feat_tgt_deb.dtype)
            ref_prototype = pf_weighted.unsqueeze(1)
            ref_bg_prototype = pe_weighted.unsqueeze(1)
            diagnostics.update({
                "reference_separability": raw_sep.detach().cpu().tolist(),
                "reference_separability_norm": sep_norm.detach().cpu().tolist(),
                "reference_weights": rwcd_weights.detach().cpu().tolist(),
                "foreground_patch_count": [int(m.sum().item()) for m in prototypes.foreground_patch_masks],
                "ring_patch_count": [int(m.sum().item()) for m in prototypes.ring_patch_masks],
                "hard_background_patch_count": [int(m.sum().item()) for m in prototypes.hard_patch_masks],
                "fallback_flags": prototypes.fallback_flags,
                "rwcd_response_min": float(rwcd_response_map.min().item()),
                "rwcd_response_max": float(rwcd_response_map.max().item()),
                "rwcd_response_mean": float(rwcd_response_map.mean().item()),
                "weighted_fg_proto_norm": float(pf_weighted.float().norm().item()),
                "weighted_env_proto_norm": float(pe_weighted.float().norm().item()),
                "weighted_contrast_norm": float(c_weighted.float().norm().item()),
            })
        else:
            ref_prototypes = []
            ref_bg_prototypes = []
            for shot_idx in range(shots):
                mask_s = downsample_mask(ref_masks[shot_idx : shot_idx + 1], height, width)
                fg = feat_refs_deb[0, shot_idx, :, mask_s]
                if fg.shape[1] > 0:
                    fg_proto = F.normalize(fg.mean(dim=1), p=2, dim=0)
                    ref_prototypes.append(fg_proto)
                    if self.use_env_suppression:
                        bg_proto = self._build_reference_bg_prototype(feat_refs_deb[0, shot_idx], mask_s, fg_proto)
                        ref_bg_prototypes.append(bg_proto)

            if not ref_prototypes:
                dtype = torch.float32 if self.pred_output == "cluster-soft" else torch.bool
                empty = torch.zeros(height, width, dtype=dtype, device=tgt_image.device)
                self.last_diagnostics = diagnostics
                self.last_visuals = visuals
                return self._finalize_mask(empty, tgt_image)

            ref_prototype = F.normalize(torch.stack(ref_prototypes).mean(dim=0), p=2, dim=0).unsqueeze(1)
            ref_bg_prototype = None
            if self.use_env_suppression and ref_bg_prototypes:
                ref_bg_prototype = F.normalize(torch.stack(ref_bg_prototypes).mean(dim=0), p=2, dim=0).unsqueeze(1)

        sim_maps = None
        if self.candidate_mode == "bidirectional" and self.correspondence_mode == "original":
            sim_maps = []
            for shot_idx in range(shots):
                feat_ref_m = feat_refs_deb[:, shot_idx]
                sim_maps.append(torch.einsum("bchw,bcxy->bhwxy", feat_ref_m, feat_tgt_deb))

        candidate_mask = self._locate_candidates(
            sim_maps,
            ref_masks,
            feat_tgt_deb,
            ref_prototype,
            ref_bg_prototype,
            height,
            width,
            feat_refs_deb=feat_refs_deb,
            rwcd_response_map=rwcd_response_map,
            rwcd_weights=rwcd_weights,
            diagnostics=diagnostics,
            visuals=visuals,
        )
        visuals["candidate_mask"] = candidate_mask.detach()
        diagnostics["candidate_intersection_area"] = int(candidate_mask.sum().item())
        if candidate_mask.sum() == 0:
            if self.pred_output == "cluster-soft":
                candidate_mask = candidate_mask.float()
            self.last_diagnostics = diagnostics
            self.last_visuals = visuals
            return self._finalize_mask(candidate_mask, tgt_image)
        if self.aggregation_mode == "candidate":
            if self.pred_output == "cluster-soft":
                candidate_mask = candidate_mask.float()
            self.last_diagnostics = diagnostics
            self.last_visuals = visuals
            return self._finalize_mask(candidate_mask, tgt_image)

        feat_tgt_flat = feat_tgt[0].reshape(channels, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_flat, self.tau).reshape(height, width)
        num_clusters = int(cluster_labels.max().item()) + 1

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(channels, -1).permute(1, 0)
        cluster_protos = compute_cluster_prototypes(feat_tgt_deb_flat, cluster_labels.view(-1), num_clusters)

        pred_mask = self._seed_and_aggregate(
            candidate_mask,
            cluster_labels,
            cluster_protos,
            num_clusters,
            ref_prototype,
            ref_bg_prototype,
            feat_tgt,
            feat_tgt_deb,
            rwcd_response_map=rwcd_response_map,
        )
        visuals["final_prediction_lowres"] = pred_mask.detach().float()
        self.last_diagnostics = diagnostics
        self.last_visuals = visuals
        return self._finalize_mask(pred_mask, tgt_image)

    def _build_reference_bg_prototype(
        self,
        feat_ref: torch.Tensor,
        mask_s: torch.Tensor,
        fg_proto: torch.Tensor,
    ) -> torch.Tensor:
        bg_all = ~mask_s
        ring = dilate_binary_mask(mask_s, self.env_ring_radius) & bg_all
        local_region = ring if ring.any() else bg_all
        local_feat = feat_ref[:, local_region]
        if local_feat.shape[1] == 0:
            return fg_proto
        local_proto = F.normalize(local_feat.mean(dim=1), p=2, dim=0)

        bg_feat = feat_ref[:, bg_all]
        if bg_feat.shape[1] == 0:
            hard_proto = local_proto
        else:
            scores = torch.einsum("c,cn->n", fg_proto, bg_feat)
            topk = max(1, int(bg_feat.shape[1] * self.hard_bg_ratio))
            hard_feat = bg_feat[:, torch.topk(scores, k=min(topk, bg_feat.shape[1]), largest=True).indices]
            hard_proto = F.normalize(hard_feat.mean(dim=1), p=2, dim=0)

        bg_proto = self.env_bg_alpha * local_proto + (1.0 - self.env_bg_alpha) * hard_proto
        return F.normalize(bg_proto, p=2, dim=0)

    def _extract_features(self, imgs: torch.Tensor) -> torch.Tensor:
        batch, frames = imgs.shape[:2]
        x = einops.rearrange(imgs, "b t c h w -> (b t) c h w")
        fmaps = self.encoder.get_intermediate_layers(x, n=1, reshape=True)[0]
        return einops.rearrange(fmaps, "(b t) c h w -> b t c h w", b=batch, t=frames)

    @torch.no_grad()
    def _build_positional_basis(self, device: str) -> torch.Tensor:
        noise_img = normalize(
            torch.zeros(1, 3, self.image_size, self.image_size),
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ).to(device)
        noise_fmaps = self.encoder.to(device).get_intermediate_layers(noise_img, n=1, reshape=True)[0]
        noise_fmaps = F.normalize(noise_fmaps, p=2, dim=1)
        positional = einops.rearrange(noise_fmaps, "b c h w -> c (b h w)")
        positional = positional - positional.mean(dim=1, keepdim=True)
        basis, _, _ = torch.linalg.svd(positional, full_matrices=False)
        return basis[:, : self.svd_components].contiguous()

    def _debias_features(self, fmaps_norm: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = fmaps_norm.shape
        x = fmaps_norm.reshape(batch * frames, channels, height * width)
        basis = self.positional_basis.to(x.device)
        projector = torch.eye(channels, device=x.device, dtype=x.dtype) - basis @ basis.T
        debiased = torch.matmul(projector.unsqueeze(0), x).reshape(batch, frames, channels, height, width)
        return F.normalize(debiased, p=2, dim=2)

    def _locate_candidates(
        self,
        sim_maps: list[torch.Tensor] | None,
        ref_masks: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        ref_prototype: torch.Tensor,
        ref_bg_prototype: torch.Tensor | None,
        height: int,
        width: int,
        feat_refs_deb: torch.Tensor | None = None,
        rwcd_response_map: torch.Tensor | None = None,
        rwcd_weights: torch.Tensor | None = None,
        diagnostics: dict | None = None,
        visuals: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.use_rwcd and rwcd_response_map is not None:
            sim_fwd = rwcd_response_map
        else:
            sim_fwd = torch.einsum("bchw,cd->bhw", feat_tgt_deb, ref_prototype).squeeze(0)
            if visuals is not None:
                visuals.setdefault("baseline_foreground_similarity", sim_fwd.detach())
            if self.use_env_in_candidate and ref_bg_prototype is not None:
                sim_bg = torch.einsum("bchw,cd->bhw", feat_tgt_deb, ref_bg_prototype).squeeze(0)
                sim_fwd = sim_fwd - self.env_bg_lambda * sim_bg
        forward_mask = sim_fwd > 0
        if forward_mask.sum() == 0:
            forward_mask = sim_fwd > float(torch.quantile(sim_fwd, 0.9))
        if visuals is not None:
            visuals["forward_response"] = sim_fwd.detach()
            visuals["forward_mask"] = forward_mask.detach()
        if diagnostics is not None:
            diagnostics["forward_mask_area"] = int(forward_mask.sum().item())
        if self.candidate_mode == "forward":
            if diagnostics is not None:
                diagnostics["backward_mask_area"] = int(forward_mask.numel())
            return forward_mask

        if self.correspondence_mode == "original":
            if sim_maps is None:
                raise RuntimeError("original bidirectional candidate mode requires similarity maps")
            votes = torch.zeros((height, width), dtype=torch.int32, device=sim_maps[0].device)
            for shot_idx, sim_m in enumerate(sim_maps):
                sim0 = sim_m[0]
                ref_h, ref_w = sim0.shape[:2]
                sim_t_to_r = sim0.permute(2, 3, 0, 1)
                best_idx = sim_t_to_r.reshape(height, width, -1).argmax(dim=2)
                rows = best_idx // ref_w
                cols = best_idx % ref_w
                ref_mask_m = downsample_mask(ref_masks[shot_idx : shot_idx + 1], ref_h, ref_w).squeeze(0)
                votes += ref_mask_m[rows, cols].to(torch.int32)
            backward_mask = votes >= math.ceil(len(sim_maps) / 2)
            if visuals is not None:
                visuals["original_backward_voting"] = (votes.float() / max(len(sim_maps), 1)).detach()
                visuals["backward_mask"] = backward_mask.detach()
            if diagnostics is not None:
                diagnostics["backward_mask_area"] = int(backward_mask.sum().item())
                diagnostics["original_backward_vote_ratio"] = float((votes.float() / max(len(sim_maps), 1)).mean().item())
            return forward_mask & backward_mask

        if feat_refs_deb is None:
            raise RuntimeError("cycle correspondence requires reference features")
        feat_tgt_flat = feat_tgt_deb[0].reshape(feat_tgt_deb.shape[1], -1).permute(1, 0)
        cycle_votes = []
        cycle_pass_ratios = []
        foreground_vote_ratios = []
        for shot_idx in range(feat_refs_deb.shape[1]):
            feat_ref = feat_refs_deb[0, shot_idx]
            ref_h, ref_w = feat_ref.shape[-2:]
            feat_ref_flat = feat_ref.reshape(feat_ref.shape[0], -1).permute(1, 0)
            matches = compute_cycle_consistency(
                feat_ref_flat,
                feat_tgt_flat,
                target_hw=(height, width),
                cycle_radius=self.cycle_radius,
                chunk_size=self.matching_chunk_size,
            )
            ref_mask_m = downsample_mask(ref_masks[shot_idx : shot_idx + 1], ref_h, ref_w).reshape(-1)
            fg_match = ref_mask_m[matches["target_to_ref_index"]]
            vote_i = fg_match & matches["cycle_pass"]
            cycle_votes.append(vote_i.unsqueeze(0))
            cycle_pass_ratios.append(float(matches["cycle_pass"].float().mean().item()))
            foreground_vote_ratios.append(float(fg_match.float().mean().item()))
        cycle_votes_t = torch.cat(cycle_votes, dim=0)
        backward_flat, vote_score = aggregate_cycle_votes(
            cycle_votes_t,
            mode=self.correspondence_mode,
            reference_weights=rwcd_weights,
            vote_threshold=self.cycle_vote_threshold,
        )
        backward_mask = backward_flat.reshape(height, width)
        if visuals is not None:
            visuals["cycle_consistent_voting"] = vote_score.reshape(height, width).detach()
            visuals["backward_mask"] = backward_mask.detach()
        if diagnostics is not None:
            diagnostics["backward_mask_area"] = int(backward_mask.sum().item())
            diagnostics["cycle_pass_ratio"] = cycle_pass_ratios
            diagnostics["foreground_vote_ratio"] = foreground_vote_ratios
            diagnostics["weighted_cycle_vote_coverage"] = float((vote_score >= self.cycle_vote_threshold).float().mean().item()) if self.correspondence_mode == "cycle_weighted" else None
            diagnostics["cycle_matching_direction"] = "target_to_reference_to_target"
        return forward_mask & backward_mask

    def _seed_and_aggregate(
        self,
        candidate_mask: torch.Tensor,
        cluster_labels: torch.Tensor,
        cluster_protos: torch.Tensor,
        num_clusters: int,
        ref_prototype: torch.Tensor,
        ref_bg_prototype: torch.Tensor | None,
        feat_tgt: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        rwcd_response_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask

        matched_ids, matched_pixels = cluster_labels[matched_mask].unique(return_counts=True)
        all_ids, all_pixels = cluster_labels[cluster_labels >= 0].unique(return_counts=True)

        cluster_areas = torch.ones(num_clusters, device=cluster_labels.device)
        cluster_areas[all_ids] = all_pixels.float()
        area_weights = torch.zeros(num_clusters, device=cluster_labels.device)
        area_weights[matched_ids] = matched_pixels.float() / cluster_areas[matched_ids].clamp_min(1.0)

        matched_protos = cluster_protos[matched_ids]
        cross_sim_matched = (ref_prototype.T @ matched_protos.T).squeeze(0)
        seed_id = int(matched_ids[int(torch.argmax(cross_sim_matched).item())].item())

        feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
        orig_protos = compute_cluster_prototypes(feat_tgt_flat, cluster_labels.view(-1), num_clusters)
        intra_sim = torch.einsum("c,kc->k", orig_protos[seed_id], orig_protos)

        if self.cluster_evidence_mode == "rwcd":
            if rwcd_response_map is None:
                raise RuntimeError("cluster_evidence_mode=rwcd requires rwcd_response_map")
            evidence_map = rwcd_response_map
            cross_sim = torch.empty(num_clusters, device=evidence_map.device, dtype=evidence_map.dtype)
            for cluster_id in range(num_clusters):
                idx = cluster_labels == cluster_id
                cross_sim[cluster_id] = evidence_map[idx].mean() if idx.any() else torch.tensor(0.0, device=evidence_map.device)
        else:
            fg_sim = torch.einsum("bchw,cd->bhw", feat_tgt_deb, ref_prototype).squeeze(0)
            bg_sim = None
            if self.use_env_suppression and ref_bg_prototype is not None:
                bg_sim = torch.einsum("bchw,cd->bhw", feat_tgt_deb, ref_bg_prototype).squeeze(0)
            cross_sim = torch.empty(num_clusters, device=fg_sim.device, dtype=fg_sim.dtype)
            for cluster_id in range(num_clusters):
                idx = cluster_labels == cluster_id
                if idx.any():
                    score = fg_sim[idx].mean()
                    if bg_sim is not None:
                        score = score - self.env_bg_lambda * bg_sim[idx].mean()
                    cross_sim[cluster_id] = score
                else:
                    cross_sim[cluster_id] = 0.0

        combined = cross_sim * intra_sim
        area_weights[seed_id] = 1.0
        combined *= area_weights

        if self.pred_output == "cluster-soft":
            scores = torch.relu(combined)
            max_score = scores.max()
            if torch.isfinite(max_score) and max_score > 0:
                scores = scores / max_score
            score_map = torch.zeros_like(cluster_labels, dtype=torch.float32)
            valid = cluster_labels >= 0
            score_map[valid] = scores[cluster_labels[valid]].float()
            return score_map

        final_mask = torch.zeros_like(cluster_labels, dtype=torch.bool)
        valid = cluster_labels >= 0
        final_mask[valid] = combined[cluster_labels[valid]] > self.merge_threshold
        return final_mask

    def _finalize_mask(self, mask: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        height, width = tgt_image.shape[-2:]
        up = upsample_mask(mask, height, width) if mask.dtype == torch.bool else upsample_score(mask, height, width)
        if self.resize_to_orig_size and self.orig_tgt_size is not None:
            if up.dtype == torch.bool:
                up = upsample_mask(up, self.orig_tgt_size[0], self.orig_tgt_size[1])
            else:
                up = upsample_score(up, self.orig_tgt_size[0], self.orig_tgt_size[1])
        return up


class AverageMeter:
    def __init__(self, class_ids: range, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.class_ids_interest = torch.tensor(list(class_ids), device=self.device)
        self.intersection_buf = torch.zeros(2, 1, device=self.device).float()
        self.union_buf = torch.zeros(2, 1, device=self.device).float()

    def update(self, inter_b: torch.Tensor, union_b: torch.Tensor, class_id: torch.Tensor) -> None:
        class_id = class_id.to(device=self.device, dtype=torch.long).reshape(1)
        self.intersection_buf.index_add_(1, class_id, inter_b.to(self.device).float())
        self.union_buf.index_add_(1, class_id, union_b.to(self.device).float())

    def compute_iou(self) -> torch.Tensor:
        denom = torch.max(torch.stack([self.union_buf, torch.ones_like(self.union_buf)]), dim=0)[0]
        iou = self.intersection_buf / denom
        iou = iou.index_select(1, self.class_ids_interest)
        return iou[1].mean() * 100


class CODMetricMeter:
    """Standard COD/SOD metrics backed by py_sod_metrics.

    py_sod_metrics expects uint8 saliency maps and ground-truth masks. Boolean
    predictions are converted to 0/255 masks, while float predictions are kept
    as continuous 0-255 saliency maps.
    """

    def __init__(self) -> None:
        self.s_measure = Smeasure()
        self.wf_measure = WeightedFmeasure()
        self.e_measure = Emeasure()
        self.f_measure = Fmeasure()
        self.mae = MAE()

    def update(self, pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> None:
        pred_np = pred_mask.detach().to("cpu").numpy().squeeze()
        if pred_mask.dtype == torch.bool:
            pred = pred_np.astype(np.uint8) * 255
        else:
            pred = (np.clip(pred_np, 0.0, 1.0) * 255).astype(np.uint8)
        gt = (gt_mask.detach().to("cpu").numpy().astype(np.uint8) > 0) * 255
        self.s_measure.step(pred=pred, gt=gt)
        self.wf_measure.step(pred=pred, gt=gt)
        self.e_measure.step(pred=pred, gt=gt)
        self.f_measure.step(pred=pred, gt=gt)
        self.mae.step(pred=pred, gt=gt)

    def summary(self) -> dict[str, float]:
        sm = self.s_measure.get_results()["sm"]
        wfm = self.wf_measure.get_results()["wfm"]
        em = self.e_measure.get_results()["em"]
        fm = self.f_measure.get_results()["fm"]
        mae = self.mae.get_results()["mae"]
        return {
            "Smeasure": float(sm),
            "wFmeasure": float(wfm),
            "adpEm": float(em["adp"]),
            "meanEm": float(np.mean(em["curve"])),
            "maxEm": float(np.max(em["curve"])),
            "adpFm": float(fm["adp"]),
            "meanFm": float(np.mean(fm["curve"])),
            "maxFm": float(np.max(fm["curve"])),
            "MAE": float(mae),
        }


def classify_prediction(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_mask.dtype == torch.bool:
        pred = pred_mask.float().unsqueeze(0)
    else:
        pred = (pred_mask >= 0.5).float().unsqueeze(0)
    gt = (gt_mask > 0).to(pred.device).float().unsqueeze(0)

    area_inter, area_pred, area_gt = [], [], []
    for pred_i, gt_i in zip(pred, gt):
        inter = pred_i[pred_i == gt_i]
        if inter.numel() == 0:
            area_inter.append(torch.tensor([0, 0], device=pred_i.device))
        else:
            area_inter.append(torch.histc(inter, bins=2, min=0, max=1))
        area_pred.append(torch.histc(pred_i, bins=2, min=0, max=1))
        area_gt.append(torch.histc(gt_i, bins=2, min=0, max=1))

    area_inter_t = torch.stack(area_inter).t()
    area_union_t = torch.stack(area_pred).t() + torch.stack(area_gt).t() - area_inter_t
    return area_inter_t, area_union_t


def format_cod_scores(scores: dict[str, float]) -> str:
    return ", ".join(f"{key} = {value:.6f}" for key, value in scores.items())


def append_results_logs(args: argparse.Namespace, miou: float, cod_scores: dict[str, float]) -> None:
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "exp_name": args.exp_name,
        "note": args.experiment_note,
        "output_dir": args.output_dir,
        "model_size": args.model_size,
        "shots": args.shots,
        "ref_selection": args.ref_selection,
        "merge_thresh": args.merge_thresh,
        "pred_output": args.pred_output,
        "use_env_suppression": args.use_env_suppression,
        "candidate_mode": args.candidate_mode,
        "aggregation_mode": args.aggregation_mode,
        "use_env_in_candidate": args.use_env_in_candidate,
        "env_bg_lambda": args.env_bg_lambda,
        "env_bg_alpha": args.env_bg_alpha,
        "env_ring_radius": args.env_ring_radius,
        "hard_bg_ratio": args.hard_bg_ratio,
        "use_rwcd": args.use_rwcd,
        "rwcd_direction_type": args.rwcd_direction_type,
        "rwcd_lambda_ring": args.rwcd_lambda_ring,
        "rwcd_lambda_hard": args.rwcd_lambda_hard,
        "rwcd_lambda_env": args.rwcd_lambda_env,
        "rwcd_weight_mode": args.rwcd_weight_mode,
        "rwcd_mu_sep": args.rwcd_mu_sep,
        "rwcd_temperature": args.rwcd_temperature,
        "rwcd_sep_norm": args.rwcd_sep_norm,
        "correspondence_mode": args.correspondence_mode,
        "cycle_radius": args.cycle_radius,
        "cycle_vote_threshold": args.cycle_vote_threshold,
        "matching_chunk_size": args.matching_chunk_size,
        "cluster_evidence_mode": args.cluster_evidence_mode,
        "tau": args.tau,
        "image_size": args.image_size,
        "svd_comps": args.svd_comps,
        "contrast_lambda": getattr(args, "contrast_lambda", ""),
        "contrast_mu": getattr(args, "contrast_mu", ""),
        "candidate_quantile": getattr(args, "candidate_quantile", ""),
        "ring_radius": getattr(args, "ring_radius", ""),
        "mIoU": miou,
        **cod_scores,
    }

    csv_path = Path(f"{args.results_log}.csv")
    md_path = Path(f"{args.results_log}.md")
    csv_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        if not csv_exists:
            writer.writeheader()
        writer.writerow(row)

    md_exists = md_path.exists()
    with open(md_path, "a") as fp:
        if not md_exists:
            fp.write("| timestamp | experiment | note | mIoU | Smeasure | wFmeasure | meanEm | meanFm | MAE | output |\n")
            fp.write("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
        fp.write(
            f"| {row['timestamp']} | {args.exp_name} | {args.experiment_note} | "
            f"{miou:.3f} | {cod_scores['Smeasure']:.6f} | {cod_scores['wFmeasure']:.6f} | "
            f"{cod_scores['meanEm']:.6f} | {cod_scores['meanFm']:.6f} | "
            f"{cod_scores['MAE']:.6f} | {args.output_dir} |\n"
        )


def find_local_dinov3_repo(explicit_repo: str | None) -> Path | None:
    candidates = []
    if explicit_repo:
        candidates.append(Path(explicit_repo).expanduser())

    candidates.extend(
        [
            Path.cwd() / "dinov3",
            Path.cwd() / "facebookresearch_dinov3_main",
            Path(torch.hub.get_dir()).expanduser() / "facebookresearch_dinov3_main",
            Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov3_main",
        ]
    )

    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "hubconf.py").is_file():
            return candidate
    return None


def load_dinov3_encoder(args: argparse.Namespace) -> nn.Module:
    weights = args.weights_path or DEFAULT_WEIGHTS[args.model_size]
    model_name = HUB_NAMES[args.model_size]
    local_repo = find_local_dinov3_repo(args.dinov3_repo)

    if local_repo is not None:
        print(f"Loading DINOv3 from local repo: {local_repo}")
        return torch.hub.load(str(local_repo), model_name, weights=weights, source="local")

    try:
        print("Loading DINOv3 from GitHub via torch.hub.")
        return torch.hub.load("facebookresearch/dinov3", model_name, weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "DINOv3 model code could not be loaded from GitHub, and no local repo "
            "with hubconf.py was found. Clone facebookresearch/dinov3 on a machine "
            "with network access, copy it to this server, then rerun with "
            "--dinov3-repo /path/to/dinov3 or set DINOV3_REPO=/path/to/dinov3."
        ) from exc


def build_model(args: argparse.Namespace) -> INSID3:
    encoder = load_dinov3_encoder(args)
    model = (
        INSID3(
        encoder=encoder,
        image_size=args.image_size,
        svd_components=args.svd_comps,
        tau=args.tau,
        merge_threshold=args.merge_thresh,
        pred_output=args.pred_output,
        use_env_suppression=args.use_env_suppression,
        candidate_mode=args.candidate_mode,
        aggregation_mode=args.aggregation_mode,
        use_env_in_candidate=args.use_env_in_candidate,
        env_bg_alpha=args.env_bg_alpha,
        env_bg_lambda=args.env_bg_lambda,
        env_ring_radius=args.env_ring_radius,
        hard_bg_ratio=args.hard_bg_ratio,
        use_rwcd=args.use_rwcd,
        rwcd_direction_type=args.rwcd_direction_type,
        rwcd_lambda_ring=args.rwcd_lambda_ring,
        rwcd_lambda_hard=args.rwcd_lambda_hard,
        rwcd_lambda_env=args.rwcd_lambda_env,
        rwcd_weight_mode=args.rwcd_weight_mode,
        rwcd_mu_sep=args.rwcd_mu_sep,
        rwcd_temperature=args.rwcd_temperature,
        rwcd_sep_norm=args.rwcd_sep_norm,
        correspondence_mode=args.correspondence_mode,
        cycle_radius=args.cycle_radius,
        cycle_vote_threshold=args.cycle_vote_threshold,
        matching_chunk_size=args.matching_chunk_size,
        cluster_evidence_mode=args.cluster_evidence_mode,
        resize_to_orig_size=False,
        device=args.device,
    ))
    for param in model.parameters():
        param.requires_grad = False
    return model


def prediction_filename(batch: dict, idx: int) -> str:
    name = batch.get("tgt_name")
    if name is None:
        return f"{idx:06d}.png"
    safe_name = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(name))
    return f"{safe_name or idx:06d}.png" if not safe_name else f"{safe_name}.png"


def save_prediction_mask(pred_mask: torch.Tensor, output_path: Path, target_size: tuple[int, int]) -> None:
    mask_img = prediction_to_image(pred_mask, target_size)
    mask_img.save(output_path)


def prediction_to_image(pred_mask: torch.Tensor, target_size: tuple[int, int]) -> Image.Image:
    mask_np = pred_mask.detach().to("cpu").numpy().squeeze()
    if pred_mask.dtype == torch.bool:
        mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255)
    else:
        mask_img = Image.fromarray((np.clip(mask_np, 0.0, 1.0) * 255).astype(np.uint8))
    if mask_img.size != target_size:
        resample = Image.NEAREST if pred_mask.dtype == torch.bool else Image.BILINEAR
        mask_img = mask_img.resize(target_size, resample=resample)
    return mask_img


def image_to_prediction_tensor(mask_img: Image.Image, device: torch.device | str) -> torch.Tensor:
    mask_np = np.array(mask_img.convert("L"), dtype=np.float32) / 255.0
    return torch.tensor(mask_np, dtype=torch.float32, device=device)


def refine_prediction_mask(pred_mask: torch.Tensor, target_size: tuple[int, int], args: argparse.Namespace) -> torch.Tensor:
    if args.refine_mode == "none":
        return pred_mask
    if args.refine_morph_size % 2 == 0:
        raise ValueError("--refine-morph-size must be odd")

    mask_img = prediction_to_image(pred_mask, target_size).convert("L")
    if args.refine_mode == "gaussian":
        refined = mask_img.filter(ImageFilter.GaussianBlur(radius=args.refine_blur_radius))
    elif args.refine_mode == "erode_gaussian":
        refined = mask_img.filter(ImageFilter.MinFilter(size=args.refine_morph_size))
        refined = refined.filter(ImageFilter.GaussianBlur(radius=args.refine_blur_radius))
    else:
        raise ValueError(f"Unknown refine mode: {args.refine_mode}")
    return image_to_prediction_tensor(refined, pred_mask.device)


def load_prediction_mask(mask_path: Path, device: torch.device | str) -> torch.Tensor:
    mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
    return torch.tensor(mask > 0, dtype=torch.bool, device=device)


def _tensor_to_gray_image(tensor: torch.Tensor, size: tuple[int, int]) -> Image.Image:
    arr = tensor.detach().float().cpu().numpy().squeeze()
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = arr * 0.0
    return Image.fromarray((arr * 255).astype(np.uint8)).resize(size, Image.BILINEAR).convert("RGB")


def _mask_overlay(image: Image.Image, mask: torch.Tensor | Image.Image, color: tuple[int, int, int]) -> Image.Image:
    base = image.convert("RGB")
    if isinstance(mask, Image.Image):
        mask_img = mask.convert("L").resize(base.size, Image.NEAREST)
    else:
        mask_arr = mask.detach().float().cpu().numpy().squeeze() > 0.5
        mask_img = Image.fromarray(mask_arr.astype(np.uint8) * 255).resize(base.size, Image.NEAREST)
    overlay = Image.new("RGB", base.size, color)
    return Image.composite(Image.blend(base, overlay, alpha=0.45), base, mask_img)


def save_module_visualization(
    output_path: Path,
    batch: dict,
    pred_mask: torch.Tensor,
    visuals: dict[str, torch.Tensor],
    diagnostics: dict,
) -> None:
    """Save a compact visual audit panel for RWCD/CCC inference."""
    cell = (192, 192)
    panels: list[tuple[str, Image.Image]] = []
    target = batch["tgt_img"].convert("RGB").resize(cell, Image.BILINEAR)
    gt = Image.fromarray((batch["tgt_mask"].numpy().astype(np.uint8) * 255)).convert("L")
    pred_img = prediction_to_image(pred_mask, batch["tgt_img"].size)
    panels.extend([
        ("target", target),
        ("ground truth", gt.resize(cell, Image.NEAREST).convert("RGB")),
        ("final prediction", pred_img.resize(cell, Image.NEAREST).convert("RGB")),
    ])
    for ref_idx, (ref_img, ref_mask) in enumerate(zip(batch["ref_imgs"][:5], batch["ref_masks"][:5])):
        ref_base = ref_img.convert("RGB").resize(cell, Image.BILINEAR)
        panels.append((f"ref {ref_idx + 1}", ref_base))
        panels.append((f"ref {ref_idx + 1} mask", _mask_overlay(ref_base, ref_mask, (255, 64, 64))))
    for key in [
        "baseline_foreground_similarity",
        "rwcd_response",
        "original_backward_voting",
        "cycle_consistent_voting",
        "forward_mask",
        "backward_mask",
        "candidate_mask",
        "final_prediction_lowres",
    ]:
        if key in visuals:
            panels.append((key, _tensor_to_gray_image(visuals[key], cell)))
    meta_lines = [
        f"target: {batch.get('tgt_name', '')}",
        f"weights: {np.round(diagnostics.get('reference_weights', []), 3).tolist()}",
        f"rel: {np.round(diagnostics.get('target_reference_relevance', []), 3).tolist()}",
        f"sep: {np.round(diagnostics.get('reference_separability', []), 3).tolist()}",
        f"cycle pass: {np.round(diagnostics.get('cycle_pass_ratio', []), 3).tolist()}",
    ]
    meta_img = Image.new("RGB", cell, "white")
    draw = ImageDraw.Draw(meta_img)
    y = 8
    for line in meta_lines:
        draw.text((8, y), line[:38], fill=(0, 0, 0))
        y += 28
    panels.append(("diagnostics", meta_img))

    cols = 4
    rows = math.ceil(len(panels) / cols)
    title_h = 24
    canvas = Image.new("RGB", (cols * cell[0], rows * (cell[1] + title_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (title, img) in enumerate(panels):
        x = (idx % cols) * cell[0]
        y0 = (idx // cols) * (cell[1] + title_h)
        draw.text((x + 4, y0 + 4), title[:32], fill=(0, 0, 0))
        canvas.paste(img, (x, y0 + title_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def global_feature_cache_path(args: argparse.Namespace, image_path: Path) -> Path:
    stat = image_path.stat()
    payload = f"{image_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{args.model_size}|{args.global_ref_image_size}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return Path(args.global_ref_cache_dir) / args.model_size / str(args.global_ref_image_size) / f"{digest}.npy"


@torch.no_grad()
def compute_dino_global_features(
    model: INSID3,
    pairs: list[tuple[Path, Path]],
    args: argparse.Namespace,
) -> np.ndarray:
    transform = build_transform(args.global_ref_image_size)
    features = []
    pending_tensors = []
    pending_cache_paths = []

    def flush_pending() -> None:
        if not pending_tensors:
            return
        batch = torch.stack(pending_tensors, dim=0).to(args.device)
        fmap = model.encoder.get_intermediate_layers(batch, n=1, reshape=True)[0]
        feat = F.normalize(fmap.mean(dim=(2, 3)), p=2, dim=1).detach().cpu().numpy().astype(np.float32)
        for cache_path, vec in zip(pending_cache_paths, feat):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, vec)
            features.append(vec)
        pending_tensors.clear()
        pending_cache_paths.clear()

    for image_path, _ in tqdm(pairs, desc="DINO global refs", ncols=80):
        cache_path = global_feature_cache_path(args, image_path)
        if cache_path.exists():
            features.append(np.load(cache_path).astype(np.float32))
            continue
        image = Image.open(image_path).convert("RGB")
        pending_tensors.append(transform(image))
        pending_cache_paths.append(cache_path)
        if len(pending_tensors) >= args.global_ref_batch_size:
            flush_pending()

    if pending_tensors:
        flush_pending()

    return np.stack(features, axis=0)


def evaluate(args: argparse.Namespace, model: INSID3, log_file: Path) -> float:
    dataset = CamoDataset(
        data_root=args.data_root,
        shots=args.shots,
        split=args.split,
        ref_data_root=args.ref_data_root,
        ref_selection=args.ref_selection,
        global_ref_pool_size=args.global_ref_pool_size,
        global_ref_mmr_lambda=args.global_ref_mmr_lambda,
    )
    if args.max_samples is not None:
        dataset.img_metadata = dataset.img_metadata[: args.max_samples]
    if args.ref_selection in {"dino_global", "dino_global_mmr"}:
        print("Building/loading DINOv3 global retrieval features.")
        img_features = compute_dino_global_features(model, dataset.img_metadata, args)
        ref_features = compute_dino_global_features(model, dataset.ref_metadata, args)
        dataset.set_global_features(img_features, ref_features)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda x: x[0],
    )

    meter = AverageMeter(dataset.class_ids, device=args.device)
    cod_meter = CODMetricMeter()
    mask_dir = Path(args.output_dir) / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_dir = Path(args.output_dir) / "diagnostics"
    if args.save_module_diagnostics or args.use_rwcd or args.correspondence_mode != "original":
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
    runtimes: list[float] = []
    peak_memories: list[float] = []
    visualization_dir = Path(args.output_dir) / "visualizations"
    visualizations_saved = 0
    ref_log_fp = None
    if args.log_ref_paths:
        ref_log_path = Path(args.output_dir) / "selected_references.csv"
        ref_log_fp = open(ref_log_path, "w", newline="")
        ref_log_writer = csv.writer(ref_log_fp)
        ref_log_writer.writerow(["index", "target_name", "target_path", "ref_paths"])

    try:
        pbar = tqdm(loader, ncols=80)
        for idx, batch in enumerate(pbar):
            if ref_log_fp is not None:
                ref_log_writer.writerow([
                    idx,
                    batch.get("tgt_name", ""),
                    batch.get("tgt_path", ""),
                    " | ".join(batch.get("ref_paths", [])),
                ])
            pred_path = mask_dir / prediction_filename(batch, idx)
            image_start = time.time()
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(args.device)
            if args.skip_existing and pred_path.exists():
                pred_mask = load_prediction_mask(pred_path, args.device)
            else:
                metadata = dict(batch.get("reference_info", {}))
                metadata["target_path"] = batch.get("tgt_path", "")
                metadata["ref_paths"] = batch.get("ref_paths", [])
                model.set_episode_metadata(metadata)
                for ref_img, ref_mask in zip(batch["ref_imgs"], batch["ref_masks"]):
                    model.set_reference(ref_img, ref_mask)
                model.set_target(batch["tgt_img"])
                pred_mask = model.segment()
                diag = dict(model.last_diagnostics)
                if diagnostic_dir.exists():
                    diag.update({
                        "target_name": batch.get("tgt_name", ""),
                        "target_path": batch.get("tgt_path", ""),
                        "ref_paths": batch.get("ref_paths", []),
                    })
                    diag_path = diagnostic_dir / f"{Path(pred_path).stem}.json"
                    with open(diag_path, "w") as fp:
                        json.dump(diag, fp, indent=2)
                if args.save_module_visualizations and visualizations_saved < 10:
                    save_module_visualization(
                        visualization_dir / f"{Path(pred_path).stem}.png",
                        batch,
                        pred_mask,
                        dict(model.last_visuals),
                        diag,
                    )
                    visualizations_saved += 1
                pred_mask = refine_prediction_mask(pred_mask, batch["tgt_img"].size, args)
                save_prediction_mask(pred_mask, pred_path, batch["tgt_img"].size)
            if args.skip_existing and pred_path.exists() and args.refine_mode != "none":
                pred_mask = refine_prediction_mask(pred_mask, batch["tgt_img"].size, args)
            runtimes.append(time.time() - image_start)
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                peak_memories.append(float(torch.cuda.max_memory_allocated(args.device)) / (1024 ** 2))
            else:
                peak_memories.append(0.0)

            tgt_mask = F.interpolate(
                batch["tgt_mask"].unsqueeze(0).unsqueeze(0).float(),
                size=pred_mask.shape,
                mode="nearest",
            ).squeeze(0).squeeze(0) > 0.5

            area_inter, area_union = classify_prediction(pred_mask, tgt_mask)
            meter.update(area_inter, area_union, batch["class_id"].to(args.device))
            cod_meter.update(pred_mask, tgt_mask)

            if (idx + 1) % 50 == 0:
                pbar.set_description(f"mIoU: {meter.compute_iou():.1f}")
    finally:
        if ref_log_fp is not None:
            ref_log_fp.close()

    miou = float(meter.compute_iou().item())
    cod_scores = cod_meter.summary()
    out_str = f"mIoU = {miou:.1f}"
    cod_str = f"COD metrics: {format_cod_scores(cod_scores)}"
    mask_str = f"Predicted masks saved to {mask_dir}"
    print(out_str)
    print(cod_str)
    print(mask_str)
    with open(log_file, "a") as fp:
        fp.write(out_str + "\n")
        fp.write(cod_str + "\n")
        fp.write(mask_str + "\n")
    append_results_logs(args, miou, cod_scores)
    run_summary = {
        "method": args.experiment_note,
        "mIoU": miou,
        **cod_scores,
        "runtime_per_image": float(np.mean(runtimes)) if runtimes else 0.0,
        "peak_gpu_memory": float(np.max(peak_memories)) if peak_memories else 0.0,
        "num_images": len(runtimes),
        "output_dir": args.output_dir,
    }
    with open(Path(args.output_dir) / "run_summary.json", "w") as fp:
        json.dump(run_summary, fp, indent=2)
    return miou


def main(args: argparse.Namespace) -> float:
    print(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.resume_output_dir:
        args.output_dir = args.resume_output_dir
    else:
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        args.output_dir = os.path.join(args.output_dir, f"{args.exp_name}_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)

    log_file = Path(args.output_dir) / "log.txt"
    with open(log_file, "a" if args.resume_output_dir else "w") as fp:
        fp.write(" ".join(sys.argv) + "\n")
        fp.write(str(vars(args)) + "\n\n")

    with open(Path(args.output_dir) / "config.json", "w") as fp:
        json.dump(vars(args), fp, indent=2, default=str)

    model = build_model(args)
    model.to(args.device)
    model.eval()

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Start clean INSID3 CAMO inference")
    start_time = time.time()
    miou = evaluate(args, model, log_file)
    print(f"Total inference time: {time.time() - start_time:.1f}s")
    return miou


if __name__ == "__main__":
    main(parse_args())
