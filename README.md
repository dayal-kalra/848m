# Multimodal Material Classification with Vision, Audio, and Tactile ViTs

Course project for CMSC848M studying multimodal learning dynamics on the ObjectFolder dataset. The code trains both single-modal and multimodal Vision Transformer (ViT) baselines for 7-class material classification.

## Project Scope

- Task: classify material into 7 classes (`Wood`, `Steel`, `Polycarbonate`, `Plastic`, `Iron`, `Ceramic`, `Glass`)
- Modalities: `vision`, `audio` (spectrogram images), `tactile`
- Models: `SingleModalViT` (one modality at a time), `MultiModalViT` (concatenated patch tokens from all three modalities)
- Baseline variants: single-modal (`vision`, `audio`, `tactile`), multimodal masked diagnostics (`v_only`, `a_only`, `t_only`), and full multimodal (`joint_all`)

## Repository Layout

```text
project/
├── train_single.py                  # Single-modal ViT training
├── train_multi.py                   # Multi-modal ViT training + modality masking modes
├── utils/
│   ├── datasets.py                  # Dataset loaders and transforms
│   ├── models.py                    # ViT model definitions
│   └── schedule.py                  # Warmup + cosine LR schedule
├── results/                         # Per-epoch CSV logs
├── ckpts/                           # Best-checkpoint files
├── plots/                           # Generated figures
├── plot_baselines.py                # Sweep plotting and run summaries
├── plot_single_vs_multi_unimodal.py # 3-panel unimodal comparison figure
├── run_min_baselines.sh             # Local smoke-run script
├── write_submit_job_single.sh       # Generate SLURM single-modal job
├── write_submit_job_multi.sh        # Generate SLURM multi-modal job
├── sync_to_cluster.sh               # Rsync project to cluster
├── sync_from_cluster.sh             # Rsync results/checkpoints back
├── lr.list                          # LR sweep values
├── wd.list                          # WD sweep values
└── proposal.tex                     # Project proposal text
```

## Dataset Format

Expected data root is `objectfolder/` with aligned filenames across modalities within each class:

```text
objectfolder/
├── train/
│   ├── vision/{0..6}/*.jpg
│   ├── audio/{0..6}/*.jpg
│   └── tactile/{0..6}/*.jpg
└── test/
    ├── vision/{0..6}/*.jpg
    ├── audio/{0..6}/*.jpg
    └── tactile/{0..6}/*.jpg
```

Current local dataset counts:

- Train: 1617 samples per modality
- Test: 406 samples per modality
- Classes: 7

Image preprocessing:

- Train: `RandomResizedCrop(224)`, `RandomHorizontalFlip(0.5)`, normalize
- Test: `Resize((224, 224))`, normalize

## Environment

Python + PyTorch project (no special framework wrapper required).

Typical install:

```bash
pip install torch torchvision matplotlib pillow
```

## Training

### Single-modal baselines

```bash
python train_single.py --modality vision
python train_single.py --modality audio
python train_single.py --modality tactile
```

### Multimodal baselines

```bash
python train_multi.py --run_mode v_only
python train_multi.py --run_mode a_only
python train_multi.py --run_mode t_only
python train_multi.py --run_mode joint_all
```

### Quick smoke run (10 epochs, batch 16)

```bash
bash run_min_baselines.sh
```

## Key Training Defaults

- Seed: `1337`
- Architecture: `img_size=224`, `patch_size=16`, `embed_dim=128`, `depth=4`, `num_heads=4`
- Optimizer: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`, `betas=(0.9, 0.95)`, `eps=1e-8`)
- Scheduler: linear warmup + cosine decay (`warmup_pct=0.2`)
- Batch size: `64` (smoke script uses `16`)
- Checkpoint rule: save best by `test_acc` (joint metric for multimodal runs)

## Results and Plots

Generate aggregate plots/tables from `results/*.csv`:

```bash
python plot_baselines.py --results_dir results --out_dir plots
```

Generate single-vs-multi unimodal comparison figure:

```bash
python plot_single_vs_multi_unimodal.py --results_dir results --epochs 10 --batch_size 16
```

### Current Best Accuracies (from checked-in CSVs)

- `singlevit_vision`: `0.8350`
- `singlevit_audio`: `0.4877`
- `singlevit_tactile`: `0.2833`
- `mmvit_v_only` (run-mode accuracy): `0.8522`
- `mmvit_a_only` (run-mode accuracy): `0.3842`
- `mmvit_t_only` (run-mode accuracy): `0.2512`
- `mmvit_joint_all` (run-mode accuracy): `0.8744`

These are from 10-epoch smoke-scale runs (`batch_size=16`) currently present in `results/`.

## Cluster Workflow (SLURM)

Write a single job script and submit:

```bash
bash write_submit_job_single.sh vision 1e-3 1e-4
sbatch submit_job.sh

bash write_submit_job_multi.sh joint_all 1e-3 1e-4
sbatch submit_job.sh
```

Sync helpers:

```bash
bash sync_to_cluster.sh
bash sync_from_cluster.sh
```

## Reproducibility Notes

- Multimodal alignment is done by sorted filename order within each class.
- `train_multi.py` always reports primary checkpoint selection using `joint_all` test accuracy for cross-run comparability.
- Per-epoch metrics are appended to CSV for both train and test.

## GitHub Setup

From this directory, initialize and push:

```bash
git init
git add .
git commit -m "Initial commit: multimodal ViT baselines"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

If you plan to publish publicly, consider excluding large datasets/checkpoints from Git history (e.g., `.gitignore` and/or Git LFS).
