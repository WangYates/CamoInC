<h1 align="center">CamoInC Accepted to AAAI 2027! 🎉🎉🎉</h1>

<p align="center">
  <strong>Visual Examples Reveal What to Match and What to Suppress.</strong>
</p>

<p align="center">
  <strong>CamoInC: Reference-Conditioned Training-Free Visual In-Context<br>
  Camouflaged Object Detection via Foreground-Environment Contrast</strong>
</p>

<p align="center">
  Ye Wang<sup>*</sup>, Bohan Guo<sup>*</sup>, Haoyu Liu, Hiu Ching Hung,<br>
  Bangqing Hua, Kai Huang, Honglin Shang, Xu Luo<sup>&dagger;</sup>
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup> Corresponding author
</p>

<p align="center">
  <a href="https://github.com/WangYates/CamoInC"><strong>Code</strong></a> &nbsp;&middot;&nbsp;
  <a href="#motivation">Motivation</a> &nbsp;&middot;&nbsp;
  <a href="#framework">Framework</a> &nbsp;&middot;&nbsp;
  <a href="#installation">Installation</a> &nbsp;&middot;&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

---

## Overview

We formulate **training-free visual in-context camouflaged object detection (COD)**: annotated camouflaged examples guide target segmentation at inference time, without task-specific training or test-time optimization. **CamoInC** instantiates this setting using frozen DINOv3 as the sole foundation model.

Our key insight is that visual demonstrations reveal both **what to match** and **what to suppress**. Reference masks define foreground appearance and confusing environmental context, enabling reference-conditioned foreground-environment contrast reasoning.

### Highlights

- **Visual demonstrations, not training samples.** Annotated references provide inference-time camouflage context.
- **Dynamic foreground-environment prototypes.** Selected references specify both matching evidence and environmental distractors.
- **From seeds to coherent masks.** Bidirectional localization is followed by feature-consistent, environment-suppressed cluster aggregation.
- **One frozen foundation model.** DINOv3 only, without learned decoders, auxiliary model cascades, or pre-built prototype repositories.

> **Training-free, not annotation-free.** Reference annotations are used only at inference time, never to train or fine-tune the model.

## Motivation

**Training-Free Visual In-Context Camouflaged Object Detection**

Can annotated camouflaged examples reveal both **what to match** and **what to suppress**, without task-specific training or auxiliary foundation-model cascades?

Beyond foreground-only matching, visual demonstrations provide both foreground appearance and confusing environmental context. CamoInC uses this context for foreground-environment contrast reasoning with frozen DINOv3.

<p align="center">
  <a href="assets/figures/motivation.png">
    <img src="assets/figures/motivation.png" width="750" alt="Motivation and paradigm positioning of CamoInC">
  </a>
</p>

<p align="center"><em>Annotated examples as inference-time camouflage context.</em></p>

## Framework

<p align="center">
  <a href="assets/figures/overall_framework.png">
    <img src="assets/figures/overall_framework.png" width="760" alt="CamoInC framework: reference retrieval, frozen DINOv3, and foreground-environment reasoning">
  </a>
</p>

**Retrieve. Match. Contrast. Aggregate.** CamoInC retrieves relevant yet diverse references, establishes position-debiased dense correspondences, and dynamically constructs foreground and environment prototypes. Bidirectional matching localizes candidate regions; environment-suppressed cluster aggregation produces coherent masks.

## Qualitative Results

<p align="center">
  <a href="assets/figures/qualitative.png">
    <img src="assets/figures/qualitative.png" width="750" alt="Qualitative comparisons: image, GT, CamoInC, RA-COD, RDVP-MSD, GenSAM, and ProMaC">
  </a>
</p>

<p align="center"><em>Selected comparisons from the paper. Left to right: image, GT, CamoInC (Ours), RA-COD, RDVP-MSD, GenSAM, and ProMaC.</em></p>

## Visualization of Foreground-Environment Contrast Reasoning

<p align="center">
  <a href="assets/figures/heatmap.png">
    <img src="assets/figures/heatmap.png" width="750" alt="Target image, foreground similarity, environment similarity, and foreground-environment contrast">
  </a>
</p>

<p align="center"><em>Target overlay &middot; Foreground similarity &middot; Environment similarity &middot; Foreground-environment contrast.</em></p>

These heatmaps visualize intermediate responses, not final segmentation masks. All figures link to their original-resolution images.

---

## Repository Structure

<details>
<summary>View repository layout</summary>

```text
CamoInC/
|-- run.py
|-- camoinc/
|   |-- core.py                  # Model, inference and evaluation logic
|   `-- runtime.py               # Feature caching and input validation
|-- configs/
|   |-- camoinc_k5.json          # Default tested 5-shot profile
|   `-- reference_stems.txt      # Reference-pool filenames, without images
|-- py_sod_metrics/              # Evaluation metrics
|-- tools/prepare_reference_pool.py
|-- tests/
|-- assets/figures/
|-- requirements.txt
|-- LICENSE
`-- NOTICE
```

</details>

## Installation

Use Linux or WSL and run commands from the directory containing `run.py`.

```bash
conda create -n camoinc python=3.10 -y
conda activate camoinc
```

Install **PyTorch 2.7.1 and torchvision 0.22.1** using the CUDA wheel appropriate for your GPU driver. See the [official version-specific installation commands](https://pytorch.org/get-started/previous-versions/#v271). For example, for a driver compatible with CUDA 12.6:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
```

Then install the remaining dependencies from the single version-pinned requirements file:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

The tested environment uses Python 3.10.20. All direct runtime dependency versions are recorded in `requirements.txt`; this is not a complete lockfile of transitive dependencies. The requirements file does not select a CUDA wheel index. The bundled `py_sod_metrics/` provides evaluation metrics and should not be replaced with another package version. DINOv3 is prepared separately below. No training is required.

## Model Preparation

Clone DINOv3. The following revision was used in the validated local environment:

```bash
git clone https://github.com/facebookresearch/dinov3.git /path/to/dinov3
git -C /path/to/dinov3 checkout 31703e4cbf1ccb7c4a72daa1350405f86754b6d1
```

Obtain the **DINOv3 ViT-L/16 LVD-1689M** checkpoint through the [official model access instructions](https://github.com/facebookresearch/dinov3#pretrained-models), following the upstream terms:

```text
dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

Place the file under `pretrain/` or provide its existing path. `--dinov3-repo` must point to the checkout containing `hubconf.py`. Model code and weights are loaded locally. Do not substitute satellite-pretrained weights or commit private download URLs.

## Dataset and Reference Preparation

Obtain datasets from their authors, respecting their terms. Supply the annotated CAMO/COD10K training references and separate test sets:

```text
/path/to/TrainDataset/train/
|-- Imgs/example.jpg
`-- GT/example.png

/path/to/TestDataset/
|-- CHAMELEON/
|   |-- Imgs/
|   `-- GT/
|-- CAMO/
|   |-- Imgs/
|   `-- GT/
|-- COD10K/
|   |-- Imgs/
|   `-- GT/
`-- NC4K/
    |-- Imgs/
    `-- GT/
```

Image/mask stems must match. Use aligned masks with foreground 255 and background 0; the loader thresholds at 128 and excludes empty GT masks. This is a paired benchmark evaluator: target GT is required for eligibility and scoring, but is not supplied to the segmentation model.

Prepare the tested reference pool using the supplied filename list:

```bash
python tools/prepare_reference_pool.py \
  --ref-root /path/to/TrainDataset/train \
  --test-root /path/to/TestDataset \
  --reference-list configs/reference_stems.txt \
  --destination data/reference_clean
```

This creates symbolic links and a local `reference_audit.json` inside a **new** destination. Source files are not changed. The helper requires all four test datasets, excludes reference/test stem collisions, and checks that every listed reference is available. Keep the source data in place.

The supplied list identifies the 3,634-reference pool used for the validated CAMO/COD10K runs. It is a specific training subset, not a claim to include every official training image. Filenames alone do not verify identical image contents. Test images and test masks must never serve as references. For a different reference pool, omit `--reference-list` and report the changed setup; matching results are not guaranteed. For a single-dataset installation, prepare and audit a disjoint reference pool separately.

## Evaluation

Set your local paths:

```bash
export TEST_ROOT="/path/to/TestDataset"
export REF_ROOT="$PWD/data/reference_clean"
export DINOV3_REPO="/path/to/dinov3"
export WEIGHTS="$PWD/pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
export CONFIG="configs/camoinc_k5.json"
```

### View arguments

```bash
python run.py --help
```

### Check inputs

```bash
python run.py \
  --config "$CONFIG" \
  --data-root "$TEST_ROOT/COD10K" \
  --ref-data-root "$REF_ROOT" \
  --weights-path "$WEIGHTS" \
  --dinov3-repo "$DINOV3_REPO" \
  --check-only
```

This checks paths, image/mask pairs and reference/test filename overlap without loading the model. It does not validate checkpoint compatibility or detect every duplicate image.

### Smoke test

```bash
python run.py \
  --config "$CONFIG" \
  --data-root "$TEST_ROOT/COD10K" \
  --ref-data-root "$REF_ROOT" \
  --weights-path "$WEIGHTS" \
  --dinov3-repo "$DINOV3_REPO" \
  --max-samples 2 \
  --output-dir outputs/smoke
```

### Full evaluation (COD10K)

Omit `--max-samples` to evaluate the full discovered test set:

```bash
python run.py \
  --config "$CONFIG" \
  --data-root "$TEST_ROOT/COD10K" \
  --ref-data-root "$REF_ROOT" \
  --weights-path "$WEIGHTS" \
  --dinov3-repo "$DINOV3_REPO" \
  --output-dir outputs/full_cod10k
```

Each invocation creates a separate run directory with native-size masks, selected references, configuration, metrics and a run summary. Do not reuse old feature caches after changing weights, encoder code or preprocessing.

| Argument | Purpose |
|---|---|
| `--config` | JSON settings; default: `configs/camoinc_k5.json` |
| `--data-root` | Target image/mask root; required |
| `--ref-data-root` | Annotated reference root; required |
| `--weights-path` | DINOv3 checkpoint; required |
| `--dinov3-repo` | Local DINOv3 checkout; required |
| `--output-dir` | Parent directory for predictions and results |
| `--cache-dir` | Feature-cache parent; default: `cache/` |
| `--max-samples` | Target limit for smoke tests; omit for full evaluation |
| `--device` | Default: `cuda`; CPU is not full-benchmark validated |
| `--check-only` | Check inputs without inference |

## Testing

```bash
python -m unittest discover -s tests -v
```

Unit tests use synthetic inputs and do not require pretrained weights. Run the two-image smoke test before a full evaluation. If results differ, check the reference list, data contents, configuration, checkpoint, encoder revision, and dependency versions. If CUDA runs out of memory, free GPU capacity; lowering image resolution changes the experiment.

## Citation

If you use CamoInC in your research, please cite:

```bibtex
@inproceedings{wang2027camoinc,
  title     = {CamoInC: Reference-Conditioned Training-Free Visual In-Context
               Camouflaged Object Detection via Foreground-Environment Contrast},
  author    = {Ye Wang and Bohan Guo and Haoyu Liu and Hiu Ching Hung
               and Bangqing Hua and Kai Huang and Honglin Shang and Xu Luo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

We thank the authors of [DINOv3](https://github.com/facebookresearch/dinov3), [INSID3](https://github.com/visinf/INSID3), and [PySODMetrics](https://github.com/lartpang/PySODMetrics). The implementation builds on the INSID3-derived codebase.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code licensing and third-party attribution. DINOv3 weights and benchmark datasets retain their respective terms and are not distributed in this repository.
