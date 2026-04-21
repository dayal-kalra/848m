"""
Plot 3-panel comparison: single-modality model vs multi-model (unimodal run_mode).

Figure panels:
- Vision accuracy vs epoch
- Audio accuracy vs epoch
- Tactile accuracy vs epoch

For each panel:
- Single curve: best singlevit_<modality> run (by peak selected accuracy)
- Multi curve: best mmvit_<modality_only> run (by peak selected accuracy)

Usage (from project/):
$ python plot_single_vs_multi_unimodal.py
"""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt


MODES = ["vision", "audio", "tactile"]
MULTI_MODE_MAP = {"vision": "v_only", "audio": "a_only", "tactile": "t_only"}


def parse_float_list(path: Path):
    vals = []
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            vals.append(float(s))
    return vals


def float_key(x: float):
    return f"{float(x):.12g}"


def in_float_list(value: float, allowed):
    for a in allowed:
        if math.isclose(value, a, rel_tol=1e-12, abs_tol=1e-15):
            return True
    return False


def read_csv_rows(path: Path):
    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise RuntimeError(f"CSV has no data rows: {path}")
    return rows


def contains_token(stem: str, token: str):
    return f"_{token}_" in f"_{stem}_"


def detect_run_kind(stem: str):
    # Return tuple: (family, mode) where family in {"single","multi"}.
    for mode in MODES:
        if contains_token(stem, f"singlevit_{mode}"):
            return ("single", mode)
    for mode, run_mode in MULTI_MODE_MAP.items():
        if contains_token(stem, f"mmvit_{run_mode}"):
            return ("multi", mode)
    if contains_token(stem, "mmvit_joint_all"):
        return ("multi_all", "joint_all")
    return None


def parse_lr_wd_from_stem(stem: str):
    # Prefer the main lr token by anchoring to the following lrminr token.
    m_lr = re.search(r"(?:^|_)lr([^_]+)_lrminr", stem)
    if m_lr is None:
        m_lr = re.search(r"(?:^|_)lr([^_]+)(?:_|$)", stem)
    m_wd = re.search(r"(?:^|_)wd([^_]+)(?:_|$)", stem)
    if m_lr is None or m_wd is None:
        raise RuntimeError(f"Could not parse lr/wd from filename stem: {stem}")
    return float(m_lr.group(1)), float(m_wd.group(1))


def parse_epochs_bs_from_stem(stem: str):
    # Supports both rich names (E10_bs16) and short names (e10_bs16).
    m_ep = re.search(r"(?:^|_)E(\d+)(?:_|$)|(?:^|_)e(\d+)(?:_|$)", stem)
    m_bs = re.search(r"(?:^|_)bs(\d+)(?:_|$)", stem)
    if m_ep is None or m_bs is None:
        raise RuntimeError(f"Could not parse epochs/batch_size from filename stem: {stem}")
    epochs = int(m_ep.group(1) or m_ep.group(2))
    bs = int(m_bs.group(1))
    return epochs, bs


def pick_metric_column(rows, family: str, multi_acc_col: str):
    header = rows[0].keys()
    if "epoch" not in header:
        raise RuntimeError("Missing required column: epoch")

    if family == "single":
        if "test_acc" not in header:
            raise RuntimeError("Single run CSV missing required column: test_acc")
        return "test_acc"

    # multi family
    if multi_acc_col == "auto":
        if "test_acc_run_mode" in header:
            return "test_acc_run_mode"
        if "test_acc" in header:
            print("[WARN] Multi CSV missing test_acc_run_mode; falling back to test_acc")
            return "test_acc"
        raise RuntimeError("Multi run CSV missing both test_acc_run_mode and test_acc")

    if multi_acc_col not in header:
        raise RuntimeError(f"Multi run CSV missing requested column: {multi_acc_col}")
    return multi_acc_col


def load_run(path: Path, family: str, multi_acc_col: str):
    rows = read_csv_rows(path)
    acc_col = pick_metric_column(rows, family=family, multi_acc_col=multi_acc_col)
    epochs = [int(r["epoch"]) for r in rows]
    acc = [float(r[acc_col]) for r in rows]
    if not epochs:
        raise RuntimeError(f"No epochs found in {path}")
    if len(epochs) != len(acc):
        raise RuntimeError(
            f"Epoch/accuracy length mismatch in {path.name}: "
            f"len(epoch)={len(epochs)} vs len(acc)={len(acc)}"
        )
    return {
        "path": path,
        "epoch_series": epochs,
        "acc": acc,
        "acc_col": acc_col,
        "best_acc": max(acc),
    }


def load_joint_all_run(path: Path):
    rows = read_csv_rows(path)
    if "epoch" not in rows[0]:
        raise RuntimeError(f"{path.name}: missing required column 'epoch'")

    epoch_series = [int(r["epoch"]) for r in rows]
    out = {"path": path, "epoch_series": epoch_series}

    # Prefer per-modality diagnostics from joint_all run.
    col_map = {
        "vision": "test_acc_v_only",
        "audio": "test_acc_a_only",
        "tactile": "test_acc_t_only",
    }
    for mode, col in col_map.items():
        if col not in rows[0]:
            if "test_acc" in rows[0]:
                print(f"[WARN] {path.name}: missing {col}, falling back to test_acc for {mode}")
                out[mode] = [float(r["test_acc"]) for r in rows]
            else:
                raise RuntimeError(f"{path.name}: missing both {col} and test_acc")
        else:
            out[mode] = [float(r[col]) for r in rows]

        if len(out[mode]) != len(epoch_series):
            raise RuntimeError(
                f"{path.name}: x/y mismatch for joint_all {mode}: "
                f"{len(epoch_series)} vs {len(out[mode])}"
            )

    # Score joint_all runs by main joint_all metric when available.
    if "test_acc" in rows[0]:
        score_series = [float(r["test_acc"]) for r in rows]
    else:
        score_series = out["vision"]
    out["best_score"] = max(score_series)
    return out


def collect_candidates(results_dir: Path, multi_acc_col: str, lrs, wds, target_epochs: int, target_bs: int):
    candidates = {m: {"single": [], "multi": []} for m in MODES}
    available_pairs = {(m, fam): set() for m in MODES for fam in ["single", "multi"]}
    joint_all_runs = []

    for csv_path in sorted(results_dir.glob("*.csv")):
        kind = detect_run_kind(csv_path.stem)
        if kind is None:
            continue
        lr, wd = parse_lr_wd_from_stem(csv_path.stem)
        epochs, bs = parse_epochs_bs_from_stem(csv_path.stem)
        if epochs != target_epochs or bs != target_bs:
            continue
        if not in_float_list(lr, lrs) or not in_float_list(wd, wds):
            continue

        family, mode = kind
        if family == "multi_all":
            run = load_joint_all_run(csv_path)
            run["lr"] = lr
            run["wd"] = wd
            run["epochs_cfg"] = epochs
            run["batch_size_cfg"] = bs
            joint_all_runs.append(run)
            continue

        run = load_run(csv_path, family=family, multi_acc_col=multi_acc_col)
        run["lr"] = lr
        run["wd"] = wd
        run["epochs_cfg"] = epochs
        run["batch_size_cfg"] = bs
        candidates[mode][family].append(run)
        available_pairs[(mode, family)].add((float_key(lr), float_key(wd)))

    return candidates, available_pairs, joint_all_runs


def warn_missing_hparams(candidates, available_pairs, lrs, wds):
    expected_pairs = {(float_key(lr), float_key(wd)) for lr in lrs for wd in wds}
    for mode in MODES:
        for family in ["single", "multi"]:
            runs = candidates[mode][family]
            tag = f"{family}:{mode}"
            if not runs:
                print(f"[WARN] No runs found for {tag} using lr.list/wd.list values")
                continue
            missing = sorted(expected_pairs - available_pairs[(mode, family)])
            if missing:
                print(f"[WARN] {tag}: missing LR/WD pairs ({len(missing)}): {missing}")


def pick_best(candidates):
    selected = {}
    for mode in MODES:
        single_runs = candidates[mode]["single"]
        multi_runs = candidates[mode]["multi"]
        if not single_runs:
            raise RuntimeError(f"No single runs found for mode={mode}")
        if not multi_runs:
            raise RuntimeError(f"No multi runs found for mode={mode} (expected mmvit_{MULTI_MODE_MAP[mode]})")

        best_single = max(single_runs, key=lambda r: r["best_acc"])
        best_multi = max(multi_runs, key=lambda r: r["best_acc"])
        selected[mode] = {"single": best_single, "multi": best_multi}
    return selected


def pick_best_joint_all(joint_all_runs):
    if not joint_all_runs:
        raise RuntimeError("No mmvit_joint_all runs found for the selected epochs/batch_size/lr/wd filters")
    return max(joint_all_runs, key=lambda r: r["best_score"])


def plot_three_panel(selected, joint_all_best, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    title_map = {"vision": "Vision", "audio": "Audio", "tactile": "Tactile"}

    for i, mode in enumerate(MODES):
        ax = axes[i]
        s = selected[mode]["single"]
        m = selected[mode]["multi"]
        j = joint_all_best
        if len(s["epoch_series"]) != len(s["acc"]):
            raise RuntimeError(
                f"single {mode}: x/y mismatch for {s['path'].name}: "
                f"{len(s['epoch_series'])} vs {len(s['acc'])}"
            )
        if len(m["epoch_series"]) != len(m["acc"]):
            raise RuntimeError(
                f"multi {mode}: x/y mismatch for {m['path'].name}: "
                f"{len(m['epoch_series'])} vs {len(m['acc'])}"
            )
        if len(j["epoch_series"]) != len(j[mode]):
            raise RuntimeError(
                f"multi_all {mode}: x/y mismatch for {j['path'].name}: "
                f"{len(j['epoch_series'])} vs {len(j[mode])}"
            )

        ax.plot(
            s["epoch_series"],
            s["acc"],
            label="single",
            linewidth=3.0,
        )
        ax.plot(
            m["epoch_series"],
            m["acc"],
            label=f"multi {mode}",
            linewidth=3.0,
        )
        ax.plot(
            j["epoch_series"],
            j[mode],
            label="multi all",
            linewidth=3.0,
        )

        ax.set_title(title_map[mode])
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.0, 1.0)
        if i == 0:
            ax.set_ylabel("Test Accuracy")
        ax.legend(fontsize=9)

    fig.suptitle("Single vs Multi (Unimodal Training) Accuracy", fontsize=22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.show()
    plt.close(fig)


def main(cfg):
    script_dir = Path(__file__).resolve().parent
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.size": 24,
            "axes.titlesize": 22,
            "axes.labelsize": 24,
            "legend.fontsize": 18,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
        }
    )

    results_dir = Path(cfg.results_dir)
    if not results_dir.is_absolute():
        results_dir = (script_dir / results_dir).resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"results_dir not found: {results_dir}")
    if not results_dir.is_dir():
        raise NotADirectoryError(f"results_dir is not a directory: {results_dir}")

    out_dir = (script_dir / "plots").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lr_list_path = (script_dir / "lr.list").resolve()
    wd_list_path = (script_dir / "wd.list").resolve()
    if not lr_list_path.exists():
        raise FileNotFoundError(f"lr.list not found: {lr_list_path}")
    if not wd_list_path.exists():
        raise FileNotFoundError(f"wd.list not found: {wd_list_path}")
    lrs = parse_float_list(lr_list_path)
    wds = parse_float_list(wd_list_path)
    if not lrs:
        raise RuntimeError(f"lr.list is empty: {lr_list_path}")
    if not wds:
        raise RuntimeError(f"wd.list is empty: {wd_list_path}")

    candidates, available_pairs, joint_all_runs = collect_candidates(
        results_dir,
        multi_acc_col="auto",
        lrs=lrs,
        wds=wds,
        target_epochs=cfg.epochs,
        target_bs=cfg.batch_size,
    )
    warn_missing_hparams(candidates, available_pairs, lrs=lrs, wds=wds)
    selected = pick_best(candidates)
    joint_all_best = pick_best_joint_all(joint_all_runs)

    out_png = out_dir / cfg.out_name
    plot_three_panel(selected, joint_all_best, out_png)

    print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="3-panel plot: single vs multi(unimodal run_mode) accuracy vs epoch"
    )
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_name", type=str, default="single_vs_multi_unimodal_acc.png")
    args = parser.parse_args()
    main(args)
