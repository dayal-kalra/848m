"""
Multi-modal ViT training script for ObjectFolder baselines.

Usage examples:
$ python project/train_multi.py --run_mode joint_all --compile=False
$ python project/train_multi.py --run_mode v_only --batch_size 64 --lr 1e-3

Notes:
- No DDP in this phase.
- Checkpoint selection follows README: best test accuracy.
"""

import argparse
import csv
import math
import os
import platform
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.datasets import MultiModalImageDataset, get_test_transform, get_train_transform
from utils.schedule import warmup_cosine_lr
from utils.models import MultiModalViT, count_total_parameters


def str2bool(x):
    return str(x).lower() in {"true", "1", "yes", "y"}


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def auto_num_workers():
    name = platform.system()
    if name in {"Darwin", "Windows"}:
        return 0
    return 4


def resolve_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_optimizer_lr(optimizer, lr_value: float):
    for group in optimizer.param_groups:
        group["lr"] = lr_value


def apply_run_mode(batch, run_mode):
    if run_mode == "joint_all":
        return batch

    if run_mode == "v_only":
        batch["audio"] = torch.zeros_like(batch["audio"])
        batch["tactile"] = torch.zeros_like(batch["tactile"])
    elif run_mode == "a_only":
        batch["vision"] = torch.zeros_like(batch["vision"])
        batch["tactile"] = torch.zeros_like(batch["tactile"])
    elif run_mode == "t_only":
        batch["vision"] = torch.zeros_like(batch["vision"])
        batch["audio"] = torch.zeros_like(batch["audio"])
    else:
        raise ValueError(f"Unknown run_mode: {run_mode}")

    return batch


@torch.no_grad()
def evaluate(model, loader, device, ctx, run_mode):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for vision, audio, tactile, label in loader:
        batch = {
            "vision": vision.to(device, non_blocking=True),
            "audio": audio.to(device, non_blocking=True),
            "tactile": tactile.to(device, non_blocking=True),
            "label": label.to(device, non_blocking=True),
        }
        batch = apply_run_mode(batch, run_mode)

        with ctx:
            out = model(batch)
            loss = out["loss"]
            pred = out["pred"].argmax(dim=1)

        bs = batch["label"].size(0)
        total_loss += loss.item() * bs
        total_correct += (pred == batch["label"]).sum().item()
        total_samples += bs

    model.train()
    return total_loss / total_samples, total_correct / total_samples


def evaluate_modes(model, loader, device, ctx, modes):
    out = {}
    for mode in modes:
        loss, acc = evaluate(model, loader, device, ctx, mode)
        out[mode] = {"loss": loss, "acc": acc}
    return out




def resolve_run_name(out_dir: Path, base_run_name: str) -> str:
    """Rewrite is default behavior: always use base run name."""
    return base_run_name


def append_csv_row(path: Path, fieldnames, row_dict):
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row_dict)
        # Force write to disk each epoch so partial runs still keep metrics.
        f.flush()
        os.fsync(f.fileno())






def get_base_run_name(cfg, total_steps):
    dataset_name = Path(cfg.data_root).name
    exp_name = f"mmvit_{cfg.run_mode}"
    return (
        f"{exp_name}_"
        f"{dataset_name}_"
        f"I{cfg.seed}_"
        f"cls{cfg.num_classes}_"
        f"img{cfg.img_size}_"
        f"p{cfg.patch_size}_"
        f"d{cfg.depth}_"
        f"h{cfg.num_heads}_"
        f"n{cfg.embed_dim}_"
        f"drop{cfg.dropout}_"
        f"optAdamW_"
        f"Twp{cfg.warmup_pct:g}_"
        f"E{cfg.epochs}_"
        f"steps{total_steps}_"
        f"lr{cfg.lr}_"
        f"lrminr{cfg.lr_min_ratio}_"
        f"wd{cfg.weight_decay}_"
        f"bs{cfg.batch_size}_"
        f"b{cfg.beta1}_{cfg.beta2}_"
        f"eps{cfg.eps}_"
        f"gc{cfg.grad_clip}"
    )


def validate_cfg(cfg):
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {cfg.epochs}")
    if cfg.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {cfg.batch_size}")
    if cfg.lr <= 0:
        raise ValueError(f"lr must be > 0, got {cfg.lr}")
    if cfg.weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {cfg.weight_decay}")
    if cfg.num_classes <= 1:
        raise ValueError(f"num_classes must be > 1, got {cfg.num_classes}")
    if cfg.img_size <= 0 or cfg.patch_size <= 0:
        raise ValueError(f"img_size and patch_size must be > 0, got img_size={cfg.img_size}, patch_size={cfg.patch_size}")
    if cfg.img_size % cfg.patch_size != 0:
        raise ValueError(f"img_size must be divisible by patch_size, got img_size={cfg.img_size}, patch_size={cfg.patch_size}")
    if cfg.warmup_pct < 0.0 or cfg.warmup_pct > 1.0:
        raise ValueError(f"warmup_pct must be in [0, 1], got {cfg.warmup_pct}")

def main(cfg):
    validate_cfg(cfg)
    script_dir = Path(__file__).resolve().parent

    data_root = Path(cfg.data_root)
    if not data_root.is_absolute():
        data_root = data_root.resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    set_seed(cfg.seed)
    device = resolve_device()
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    device_type = "cuda" if device.type == "cuda" else "cpu"

    ptdtype = torch.float32
    if device.type == "cuda":
        ptdtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    ctx = nullcontext() if device.type != "cuda" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    num_workers = cfg.num_workers if cfg.num_workers >= 0 else auto_num_workers()

    train_tf = get_train_transform(img_size=cfg.img_size)
    test_tf = get_test_transform(img_size=cfg.img_size)

    train_ds = MultiModalImageDataset(root_dir=str(data_root), split="train", transform=train_tf)
    test_ds = MultiModalImageDataset(root_dir=str(data_root), split="test", transform=test_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MultiModalViT(
        num_classes=cfg.num_classes,
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
    )

    model.to(device)

    if cfg.compile:
        print("Compiling model...")
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    total_params = count_total_parameters(model)

    total_steps = cfg.epochs * len(train_loader)
    if total_steps <= 0:
        raise RuntimeError(f"total_steps must be > 0 (epochs={cfg.epochs}, len(train_loader)={len(train_loader)})")
    cfg.warmup_steps = int(total_steps * cfg.warmup_pct)
    if cfg.warmup_pct > 0.0 and cfg.warmup_steps == 0:
        cfg.warmup_steps = 1
    global_step = 0

    out_dir = (script_dir / "results").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = (script_dir / "ckpts").resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    auto_base = get_base_run_name(cfg, total_steps)
    if cfg.run_name:
        # run_name is a prefix, descriptor is always appended to avoid ambiguous filenames
        base_run_name = f"{cfg.run_name}_{auto_base}"
    else:
        base_run_name = auto_base

    run_name = resolve_run_name(out_dir, base_run_name)
    csv_path = out_dir / f"{run_name}.csv"
    ckpt_path = ckpt_dir / f"{run_name}_best.ckpt"

    # rewrite is default and always on
    if csv_path.exists():
        print(f"rewrite(default): removing existing CSV {csv_path}")
        csv_path.unlink()
    if ckpt_path.exists():
        print(f"rewrite(default): removing existing checkpoint {ckpt_path}")
        ckpt_path.unlink()

    best_test_acc = -1.0

    fieldnames = [
        "epoch",
        "lr_epoch_end",
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
        "test_loss_run_mode",
        "test_acc_run_mode",
        "test_loss_joint_all",
        "test_acc_joint_all",
        "test_loss_v_only",
        "test_acc_v_only",
        "test_loss_a_only",
        "test_acc_a_only",
        "test_loss_t_only",
        "test_acc_t_only",
        "total_params",
        "run_mode",
    ]

    print(f"device: {device}")
    print(f"cuda_available: {cuda_available}, mps_available: {mps_available}")
    print(f"data_root: {data_root}")
    print(f"num_workers: {num_workers}")
    print(f"steps_per_epoch: {len(train_loader)}")
    print(f"total_steps: {total_steps}")
    warmup_pct_display = 100.0 * cfg.warmup_steps / total_steps
    print(f"warmup_pct: {cfg.warmup_pct:g}")
    print(f"warmup_steps: {cfg.warmup_steps} ({warmup_pct_display:.1f}% of total)")
    if cfg.warmup_steps >= total_steps:
        print(
            f"[WARN] warmup_steps ({cfg.warmup_steps}) >= total_steps ({total_steps}). "
            "LR schedule will be warmup-dominated for this run."
        )
    print(f"total_params: {total_params}")
    print(f"run_name: {run_name}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        lr_step = cfg.lr

        for vision, audio, tactile, label in train_loader:
            batch = {
                "vision": vision.to(device, non_blocking=True),
                "audio": audio.to(device, non_blocking=True),
                "tactile": tactile.to(device, non_blocking=True),
                "label": label.to(device, non_blocking=True),
            }
            batch = apply_run_mode(batch, cfg.run_mode)

            lr_step = warmup_cosine_lr(
                step=global_step,
                total_steps=total_steps,
                lr_peak=cfg.lr,
                lr_min_ratio=cfg.lr_min_ratio,
                warmup_steps=cfg.warmup_steps,
            )
            set_optimizer_lr(optimizer, lr_step)

            optimizer.zero_grad(set_to_none=True)
            with ctx:
                out = model(batch)
                loss = out["loss"]
            loss.backward()

            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()

            pred = out["pred"].argmax(dim=1)
            bs = batch["label"].size(0)
            total_loss += loss.item() * bs
            total_correct += (pred == batch["label"]).sum().item()
            total_samples += bs

            global_step += 1

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # Primary evaluation is always joint_all for fair cross-run comparison.
        test_loss, test_acc = evaluate(model, test_loader, device, ctx, "joint_all")
        if cfg.run_mode == "joint_all":
            test_loss_run_mode, test_acc_run_mode = test_loss, test_acc
        else:
            test_loss_run_mode, test_acc_run_mode = evaluate(model, test_loader, device, ctx, cfg.run_mode)
        mode_metrics = evaluate_modes(model, test_loader, device, ctx, ["joint_all", "v_only", "a_only", "t_only"])

        print(
            f"[Epoch {epoch:03d}] LR: {lr_step:.6e} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Test(joint_all) Loss: {test_loss:.4f}, Acc: {test_acc:.4f} | "
            f"Run({cfg.run_mode}) Acc: {test_acc_run_mode:.4f} | "
            f"Joint Acc: {mode_metrics['joint_all']['acc']:.4f}, "
            f"V Acc: {mode_metrics['v_only']['acc']:.4f}, "
            f"A Acc: {mode_metrics['a_only']['acc']:.4f}, "
            f"T Acc: {mode_metrics['t_only']['acc']:.4f}"
        )

        append_csv_row(
            csv_path,
            fieldnames,
            {
                "epoch": epoch,
                "lr_epoch_end": lr_step,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_loss_run_mode": test_loss_run_mode,
                "test_acc_run_mode": test_acc_run_mode,
                "test_loss_joint_all": mode_metrics["joint_all"]["loss"],
                "test_acc_joint_all": mode_metrics["joint_all"]["acc"],
                "test_loss_v_only": mode_metrics["v_only"]["loss"],
                "test_acc_v_only": mode_metrics["v_only"]["acc"],
                "test_loss_a_only": mode_metrics["a_only"]["loss"],
                "test_acc_a_only": mode_metrics["a_only"]["acc"],
                "test_loss_t_only": mode_metrics["t_only"]["loss"],
                "test_acc_t_only": mode_metrics["t_only"]["acc"],
                "total_params": total_params,
                "run_mode": cfg.run_mode,
            },
        )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "test_acc": test_acc,
                "test_loss": test_loss,
                "test_loss_run_mode": test_loss_run_mode,
                "test_acc_run_mode": test_acc_run_mode,
                "test_loss_joint_all": mode_metrics["joint_all"]["loss"],
                "test_acc_joint_all": mode_metrics["joint_all"]["acc"],
                "test_loss_v_only": mode_metrics["v_only"]["loss"],
                "test_acc_v_only": mode_metrics["v_only"]["acc"],
                "test_loss_a_only": mode_metrics["a_only"]["loss"],
                "test_acc_a_only": mode_metrics["a_only"]["acc"],
                "test_loss_t_only": mode_metrics["t_only"]["loss"],
                "test_acc_t_only": mode_metrics["t_only"]["acc"],
                "config": vars(cfg),
                "total_params": total_params,
                "run_mode": cfg.run_mode,
            }
            torch.save(ckpt, ckpt_path)
            print(f"Saved best checkpoint to {ckpt_path} (joint_all test_acc={test_acc:.4f})")

    print(f"Training complete. Best test accuracy: {best_test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-modal ViT baseline training")

    parser.add_argument("--data_root", type=str, default="objectfolder")
    parser.add_argument("--run_name", type=str, default="")

    parser.add_argument("--run_mode", type=str, choices=["joint_all", "v_only", "a_only", "t_only"], required=True)

    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num_workers", type=int, default=-1)

    parser.add_argument("--compile", type=str2bool, default=False)

    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--warmup_pct", type=float, default=0.2)
    parser.add_argument("--lr_min_ratio", type=float, default=0.0)

    args = parser.parse_args()
    main(args)
