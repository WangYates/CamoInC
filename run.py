"""CamoInC: Training-Free In-Context Camouflaged Object Detection."""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def make_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/camoinc_k5.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ref-data-root", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, required=True)
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args(argv)
    if options.max_samples is not None and options.max_samples < 1:
        parser.error("--max-samples must be positive")
    for name in ["data_root", "ref_data_root", "weights_path", "dinov3_repo"]:
        value = getattr(options, name).resolve()
        if not value.exists():
            parser.error(f"Missing {name}: {value}")
        setattr(options, name, value)
    if not (options.dinov3_repo / "hubconf.py").is_file():
        parser.error("Local DINOv3 repository must contain hubconf.py")
    return options


def main(argv=None):
    options = make_args(argv)
    from camoinc.runtime import cache_namespace, core, install_io_fixes, validate_dataset
    import torch

    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]]
        args = core.parse_args()
    finally:
        sys.argv = old_argv
    settings = json.loads(options.config.read_text())
    for key, value in settings.items():
        if key not in vars(args):
            raise ValueError(f"Unknown configuration key: {key}")
        setattr(args, key, value)
    if args.shots < 1 or args.image_size % 16 or not 0 < args.tau < 1:
        raise ValueError("Invalid shots, image size or clustering threshold")
    if args.use_rwcd or args.correspondence_mode != "original" or args.cluster_evidence_mode != "original":
        raise ValueError("Research-only RWCD/CCC modules are disabled in this release entry point")
    for key in ["data_root", "ref_data_root", "weights_path", "dinov3_repo", "device", "max_samples"]:
        value = getattr(options, key)
        setattr(args, key, str(value) if isinstance(value, Path) else value)
    args.num_workers = 0
    args.skip_existing = False
    args.log_ref_paths = True
    core.validate_module_args(args)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose --device cpu if intended")
    inventory = validate_dataset(args)
    print(json.dumps(inventory, indent=2))
    if options.check_only:
        return
    run_dir = options.output_dir.resolve() / (
        options.data_root.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(run_dir)
    args.resume_output_dir = str(run_dir)
    args.results_log = str(run_dir / "metrics")
    args.global_ref_cache_dir = str(options.cache_dir.resolve() /
                                   cache_namespace(options.weights_path, options.dinov3_repo))
    args.experiment_note = "camoinc:" + options.config.stem
    args.exp_name = "camoinc"
    manifest = {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "dataset": inventory,
                "source_sha256": hashlib.sha256((ROOT / "camoinc/core.py").read_bytes()).hexdigest(),
                "config": settings, "command": sys.argv,
                "status": "running", "scope": "smoke" if args.max_samples else "full_dataset"}
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    install_io_fixes()
    try:
        core.main(args)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
