"""
Plot baseline experiment results across LR/WD choices.

This script scans result CSV files, groups by experiment and hyperparameters,
and generates comparison plots for test accuracy and test loss.

Example:
$ python project/plot_baselines.py
$ python project/plot_baselines.py --results_dir project/results --out_dir project/plots
"""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt


def parse_float_list(path: Path):
    vals = []
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            vals.append(float(s))
    return vals


def read_csv_rows(path: Path):
    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def float_key(x: float):
    # Stable key for set membership and grouping of CLI-provided hparams.
    return f"{float(x):.12g}"


def in_float_list(value: float, allowed):
    if not allowed:
        return True
    for a in allowed:
        if math.isclose(value, a, rel_tol=1e-12, abs_tol=1e-15):
            return True
    return False


def require_columns(csv_path: Path, rows, cols):
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise RuntimeError(f"{csv_path.name}: missing required columns {missing}")




def parse_run_metadata_from_stem(stem: str):
    """Parse experiment metadata from flexible filename stems.

    Supports both old concise naming and new hyperparameter-rich naming.
    Returns dict or None.
    """
    # mode token: modevision/modeaudio/modetactile/modejoint_all/modev_only/modea_only/modet_only
    m_mode = re.search(r"(?:^|_)mode(vision|audio|tactile|joint_all|v_only|a_only|t_only)(?:_|$)", stem)
    # Prefer the main lr token by anchoring to the following lrminr token.
    m_lr = re.search(r"(?:^|_)lr([^_]+)_lrminr", stem)
    if m_lr is None:
        m_lr = re.search(r"(?:^|_)lr([^_]+)(?:_|$)", stem)
    m_wd = re.search(r"(?:^|_)wd([^_]+)", stem)
    m_seed = re.search(r"(?:^|_)I(\d+)(?:_|$)|(?:^|_)seed(\d+)(?:_|$)", stem)
    m_ep = re.search(r"(?:^|_)(?:T|E)(\d+)(?:_|$)|(?:^|_)e(\d+)(?:_|$)", stem)
    m_bs = re.search(r"(?:^|_)bs(\d+)(?:_|$)", stem)

    # fallback for old short names where mode was embedded as singlevit_vision / mmvit_joint_all
    if not m_mode:
        m_short_single = re.search(r"singlevit_(vision|audio|tactile)", stem)
        m_short_multi = re.search(r"mmvit_(joint_all|v_only|a_only|t_only)", stem)
        if m_short_single:
            mode = m_short_single.group(1)
        elif m_short_multi:
            mode = m_short_multi.group(1)
        else:
            mode = None
    else:
        mode = m_mode.group(1)

    if mode is None or m_lr is None or m_wd is None:
        return None

    seed = None
    if m_seed is not None:
        seed = int(m_seed.group(1) or m_seed.group(2))

    epochs = None
    if m_ep is not None:
        epochs = int(m_ep.group(1) or m_ep.group(2))

    bs = None
    if m_bs is not None:
        bs = int(m_bs.group(1))

    if mode in {"vision", "audio", "tactile"}:
        exp_name = f"single_{mode}"
        exp_type = "single"
    else:
        exp_name = f"mmvit_{mode}"
        exp_type = "multi"

    return {
        "exp_name": exp_name,
        "exp_type": exp_type,
        "mode": mode,
        "lr": float(m_lr.group(1)),
        "wd": float(m_wd.group(1)),
        "seed": seed if seed is not None else -1,
        "epochs": epochs if epochs is not None else -1,
        "batch_size": bs if bs is not None else -1,
    }


def collect_runs(results_dir: Path, lrs, wds, strict=True):
    runs = []
    for csv_path in sorted(results_dir.glob("*.csv")):
        stem = csv_path.stem

        parsed = parse_run_metadata_from_stem(stem)
        if parsed is None:
            if strict:
                raise ValueError(f"Unrecognized result filename format: {csv_path.name}")
            continue

        exp_type = parsed["exp_type"]
        exp_name = parsed["exp_name"]
        lr = parsed["lr"]
        wd = parsed["wd"]
        seed = parsed["seed"]
        epochs = parsed["epochs"]
        bs = parsed["batch_size"]

        if not in_float_list(lr, lrs):
            continue
        if not in_float_list(wd, wds):
            continue

        rows = read_csv_rows(csv_path)
        if not rows:
            raise RuntimeError(f"Result CSV has no data rows: {csv_path}")
        require_columns(csv_path, rows, ["epoch", "test_acc", "test_loss"])

        # Per-epoch series
        ep = [int(r["epoch"]) for r in rows]
        test_acc = [float(r["test_acc"]) for r in rows]
        test_loss = [float(r["test_loss"]) for r in rows]

        # Optional richer metrics (for current multi script).
        test_acc_run_mode = None
        test_loss_run_mode = None
        if "test_acc_run_mode" in rows[0] and "test_loss_run_mode" in rows[0]:
            test_acc_run_mode = [float(r["test_acc_run_mode"]) for r in rows]
            test_loss_run_mode = [float(r["test_loss_run_mode"]) for r in rows]

        best_idx = max(range(len(test_acc)), key=lambda i: test_acc[i])

        runs.append(
            {
                "path": csv_path,
                "exp_type": exp_type,
                "exp_name": exp_name,
                "lr": lr,
                "wd": wd,
                "seed": seed,
                "epochs": epochs,
                "batch_size": bs,
                "epoch_series": ep,
                "test_acc_series": test_acc,
                "test_loss_series": test_loss,
                "test_acc_run_mode_series": test_acc_run_mode,
                "test_loss_run_mode_series": test_loss_run_mode,
                "best_test_acc": test_acc[best_idx],
                "best_test_loss": test_loss[best_idx],
                "best_epoch": ep[best_idx],
            }
        )

    return runs




def warn_missing_hparams(runs, lrs, wds):
    """Warn if requested LR/WD values or combinations are missing in results."""
    if not runs:
        return

    exp_names = sorted(set(r["exp_name"] for r in runs))

    observed_lrs_global = {float_key(r["lr"]) for r in runs}
    observed_wds_global = {float_key(r["wd"]) for r in runs}

    missing_lrs_global = [lr for lr in lrs if float_key(lr) not in observed_lrs_global]
    missing_wds_global = [wd for wd in wds if float_key(wd) not in observed_wds_global]

    if missing_lrs_global:
        print(f"[WARN] Missing LR values (global): {missing_lrs_global}")
    if missing_wds_global:
        print(f"[WARN] Missing WD values (global): {missing_wds_global}")

    for exp in exp_names:
        subset = [r for r in runs if r["exp_name"] == exp]
        exp_lrs = {float_key(r["lr"]) for r in subset}
        exp_wds = {float_key(r["wd"]) for r in subset}
        missing_lrs = [lr for lr in lrs if float_key(lr) not in exp_lrs]
        missing_wds = [wd for wd in wds if float_key(wd) not in exp_wds]

        if missing_lrs:
            print(f"[WARN] {exp}: missing LR values {missing_lrs}")
        if missing_wds:
            print(f"[WARN] {exp}: missing WD values {missing_wds}")

        observed_pairs = {(float_key(r["lr"]), float_key(r["wd"])) for r in subset}
        missing_pairs = []
        for lr in lrs:
            for wd in wds:
                if (float_key(lr), float_key(wd)) not in observed_pairs:
                    missing_pairs.append((lr, wd))

        if missing_pairs:
            print(f"[WARN] {exp}: missing LR/WD pairs ({len(missing_pairs)}): {missing_pairs}")


def plot_curves_for_experiment(runs, exp_name: str, out_dir: Path):
    subset = [r for r in runs if r["exp_name"] == exp_name]
    if not subset:
        return

    # Accuracy curves
    plt.figure(figsize=(10, 6))
    for r in subset:
        label = f"lr={r['lr']}, wd={r['wd']}, seed={r['seed']}"
        plt.plot(r["epoch_series"], r["test_acc_series"], label=label)
    plt.title(f"{exp_name}: Test Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"{exp_name}_test_acc.png", dpi=180)
    plt.close()

    # Optional run-mode curves for multi runs in current format.
    if any(r["test_acc_run_mode_series"] is not None for r in subset):
        plt.figure(figsize=(10, 6))
        for r in subset:
            if r["test_acc_run_mode_series"] is None:
                continue
            label = f"lr={r['lr']}, wd={r['wd']}, seed={r['seed']}"
            plt.plot(r["epoch_series"], r["test_acc_run_mode_series"], label=label)
        plt.title(f"{exp_name}: Test Accuracy (Run Mode) vs Epoch")
        plt.xlabel("Epoch")
        plt.ylabel("Test Accuracy (Run Mode)")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{exp_name}_test_acc_run_mode.png", dpi=180)
        plt.close()

    # Loss curves
    plt.figure(figsize=(10, 6))
    for r in subset:
        label = f"lr={r['lr']}, wd={r['wd']}, seed={r['seed']}"
        plt.plot(r["epoch_series"], r["test_loss_series"], label=label)
    plt.title(f"{exp_name}: Test Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"{exp_name}_test_loss.png", dpi=180)
    plt.close()


def plot_best_summary(runs, out_dir: Path):
    if not runs:
        return

    # Best run per experiment by test accuracy
    best_by_exp = {}
    for r in runs:
        cur = best_by_exp.get(r["exp_name"])
        if cur is None or r["best_test_acc"] > cur["best_test_acc"]:
            best_by_exp[r["exp_name"]] = r

    exps = sorted(best_by_exp.keys())
    best_acc = [best_by_exp[e]["best_test_acc"] for e in exps]
    best_loss = [best_by_exp[e]["best_test_loss"] for e in exps]

    plt.figure(figsize=(11, 5))
    plt.bar(exps, best_acc)
    plt.title("Best Test Accuracy by Experiment (across LR/WD)")
    plt.ylabel("Best Test Accuracy")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "summary_best_test_acc.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.bar(exps, best_loss)
    plt.title("Test Loss at Best-Accuracy Checkpoint by Experiment")
    plt.ylabel("Test Loss")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "summary_test_loss_at_best_acc.png", dpi=180)
    plt.close()


def write_run_table(runs, out_dir: Path):
    out_csv = out_dir / "run_summary.csv"
    fieldnames = [
        "exp_name",
        "lr",
        "wd",
        "seed",
        "epochs",
        "batch_size",
        "best_epoch",
        "best_test_acc",
        "best_test_loss",
        "csv_path",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(runs, key=lambda x: (x["exp_name"], x["lr"], x["wd"], x["seed"])):
            w.writerow(
                {
                    "exp_name": r["exp_name"],
                    "lr": r["lr"],
                    "wd": r["wd"],
                    "seed": r["seed"],
                    "epochs": r["epochs"],
                    "batch_size": r["batch_size"],
                    "best_epoch": r["best_epoch"],
                    "best_test_acc": r["best_test_acc"],
                    "best_test_loss": r["best_test_loss"],
                    "csv_path": str(r["path"]),
                }
            )


def main(cfg):
    script_dir = Path(__file__).resolve().parent

    results_dir = Path(cfg.results_dir)
    if not results_dir.is_absolute():
        results_dir = (script_dir / results_dir).resolve()

    out_dir = Path(cfg.out_dir)
    if not out_dir.is_absolute():
        out_dir = (script_dir / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.exists():
        raise FileNotFoundError(f"results_dir not found: {results_dir}")
    if not results_dir.is_dir():
        raise NotADirectoryError(f"results_dir is not a directory: {results_dir}")

    lr_list_path = Path(cfg.lr_list)
    if not lr_list_path.is_absolute():
        lr_list_path = (script_dir / lr_list_path).resolve()

    wd_list_path = Path(cfg.wd_list)
    if not wd_list_path.is_absolute():
        wd_list_path = (script_dir / wd_list_path).resolve()

    if not lr_list_path.exists():
        raise FileNotFoundError(f"lr_list file not found: {lr_list_path}")
    if not wd_list_path.exists():
        raise FileNotFoundError(f"wd_list file not found: {wd_list_path}")

    lrs = parse_float_list(lr_list_path)
    wds = parse_float_list(wd_list_path)

    if len(lrs) == 0:
        raise RuntimeError(f"lr_list is empty: {lr_list_path}")
    if len(wds) == 0:
        raise RuntimeError(f"wd_list is empty: {wd_list_path}")

    runs = collect_runs(results_dir, lrs=lrs, wds=wds, strict=cfg.strict)
    if not runs:
        raise RuntimeError(f"No matching CSV runs found in {results_dir} for provided lr/wd lists")

    warn_missing_hparams(runs, lrs, wds)

    experiments = sorted(set(r["exp_name"] for r in runs))

    for exp in experiments:
        plot_curves_for_experiment(runs, exp, out_dir)

    plot_best_summary(runs, out_dir)
    write_run_table(runs, out_dir)

    print(f"Saved plots and summary to: {out_dir}")
    print(f"Found {len(runs)} runs across {len(experiments)} experiments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot baseline results across hparams and experiment modes")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="plots")
    parser.add_argument("--lr_list", type=str, default="lr.list")
    parser.add_argument("--wd_list", type=str, default="wd.list")
    parser.add_argument("--strict", type=lambda x: str(x).lower() in {"true","1","yes","y"}, default=True)
    args = parser.parse_args()
    main(args)
