"""probe_v2.py - Orchestrate val-only v2 probes (Steps A, B, B2, C) with wall-clock logging and resume safety."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import config
from common.utils import ensure_dirs, save_json, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v2 optimization probes (val-only).")
    parser.add_argument("--step", required=True, choices=["A", "B", "B2a", "B2b", "C"])
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of probe names in the step.")
    parser.add_argument("--image-size", type=str, default="128", help="Chosen image size for Steps B/B2/C.")
    parser.add_argument("--recipe", choices=["i_current", "ii_llrd_ema", "iii_strong_aug"], default="i_current",
                        help="Chosen recipe for Steps B2/C.")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: list[str], logger) -> float:
    logger.info("Running: %s", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(config.PROJECT_ROOT), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    return dt


def collect_probe_row(name: str, extra: dict, metrics_path: Path, wall_sec: float) -> dict:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    val = data["val"]
    tr = data["training"]
    mod = val["per_class"]["ModerateDemented"]
    return {
        "probe": name,
        **extra,
        "best_epoch": tr["best_epoch"],
        "epochs_completed": tr["epochs_completed"],
        "mean_sec_per_epoch": tr["mean_sec_per_epoch"],
        "wall_min": round(wall_sec / 60.0, 2),
        "val_loss": val["loss"],
        "val_accuracy": val["accuracy"],
        "val_balanced_acc": val["balanced_accuracy"],
        "val_macro_f1": val["macro_f1"],
        "val_macro_ovr_auc": val["macro_ovr_auc"],
        "val_moderate_recall": mod["recall"],
    }


def recipe_flags(recipe: str) -> list[str]:
    if recipe == "i_current":
        return ["--lr", "1e-4"]
    if recipe == "ii_llrd_ema":
        return ["--lr", "1.5e-4", "--head-lr", "4e-4", "--llrd", "0.75", "--ema", "0.999"]
    if recipe == "iii_strong_aug":
        return ["--lr", "1.5e-4", "--head-lr", "4e-4", "--llrd", "0.75", "--ema", "0.999", "--mixup", "0.2", "--strong-aug", "--erasing", "0.25"]
    raise ValueError(f"Unknown recipe: {recipe}")


def main() -> int:
    args = parse_args()
    ensure_dirs()
    metrics_dir = config.OUTPUT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = config.OUTPUT_DIR / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"probe_{args.step}", config.LOG_DIR / f"probe_{args.step}.log")

    epochs = 1 if args.smoke else 5
    py = sys.executable

    if args.step == "A":
        configs = [
            ("res_128", "128", {"image_size": "128"}),
            ("res_160", "160", {"image_size": "160"}),
            ("res_208x176", "208x176", {"image_size": "208x176"}),
        ]
        if args.only:
            configs = [c for c in configs if c[0] in args.only or c[1] in args.only]
        out_csv = metrics_dir / "resolution_probe.csv"

        rows = []
        total_t0 = time.perf_counter()
        for name, sz, extra in configs:
            prefix = f"probes/stepA_{name}"
            m_path = config.OUTPUT_DIR / f"{prefix}_metrics.json"
            if m_path.exists() and not args.smoke:
                logger.info("Reusing completed probe %s (%s).", name, m_path.name)
                dt = json.loads(m_path.read_text(encoding="utf-8"))["training"]["total_sec"]
            else:
                cmd = [
                    py, "train_model1.py",
                    "--tag", "v2", "--variant", "femto", "--mode", "finetune",
                    "--imbalance", "sampler", "--image-size", sz,
                    "--epochs", str(epochs), "--lr", "1e-4", "--warmup-epochs", "1",
                    "--patience", "0", "--val-only", "--out-prefix", prefix, "--resume",
                ]
                if args.smoke:
                    cmd.append("--smoke")
                dt = run_cmd(cmd, logger)
            if not args.smoke:
                rows.append(collect_probe_row(name, extra, m_path, dt))

        if not args.smoke and out_csv.exists() and args.only:
            # Merge with existing rows so partial --only runs keep full table
            existing = {r["probe"]: r for r in csv.DictReader(open(out_csv, encoding="utf-8"))}
            for r in rows:
                existing[r["probe"]] = r
            rows = [existing[k] for k in ("res_128", "res_160", "res_208x176") if k in existing]

        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            logger.info("Step A elapsed: %.1f min | Saved %s", (time.perf_counter() - total_t0) / 60.0, out_csv)

    elif args.step == "B":
        configs = [
            ("i_current", {"recipe": "i_current"}),
            ("ii_llrd_ema", {"recipe": "ii_llrd_ema"}),
            ("iii_strong_aug", {"recipe": "iii_strong_aug"}),
        ]
        if args.only:
            configs = [c for c in configs if c[0] in args.only]
        out_csv = metrics_dir / "recipe_probe.csv"
        rows = []
        total_t0 = time.perf_counter()
        for name, extra in configs:
            prefix = f"probes/stepB_{name}_{args.image_size}"
            m_path = config.OUTPUT_DIR / f"{prefix}_metrics.json"
            if m_path.exists() and not args.smoke:
                dt = json.loads(m_path.read_text(encoding="utf-8"))["training"]["total_sec"]
            else:
                cmd = [
                    py, "train_model1.py",
                    "--tag", "v2", "--variant", "femto", "--mode", "finetune",
                    "--imbalance", "sampler", "--image-size", args.image_size,
                    "--epochs", str(epochs), "--warmup-epochs", "1",
                    "--patience", "0", "--val-only", "--out-prefix", prefix, "--resume",
                    *recipe_flags(name),
                ]
                if args.smoke:
                    cmd.append("--smoke")
                dt = run_cmd(cmd, logger)
            if not args.smoke:
                rows.append(collect_probe_row(name, {"image_size": args.image_size, **extra}, m_path, dt))

        if not args.smoke and out_csv.exists() and args.only:
            existing = {r["probe"]: r for r in csv.DictReader(open(out_csv, encoding="utf-8"))}
            for r in rows:
                existing[r["probe"]] = r
            rows = [existing[k] for k in ("i_current", "ii_llrd_ema", "iii_strong_aug") if k in existing]

        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            logger.info("Step B elapsed: %.1f min | Saved %s", (time.perf_counter() - total_t0) / 60.0, out_csv)

    elif args.step == "B2a":
        configs = [
            ("imagenet_pretrained", "finetune", recipe_flags(args.recipe)),
            ("random_init", "scratch", ["--lr", "1e-3", "--llrd", "0.0", "--ema", "0.999" if "llrd" in args.recipe or "strong" in args.recipe else "0.0"]),
        ]
        out_csv = metrics_dir / "pretraining_probe.csv"
        rows = []
        for name, mode, extra_flags in configs:
            prefix = f"probes/stepB2a_{name}_{args.image_size}"
            m_path = config.OUTPUT_DIR / f"{prefix}_metrics.json"
            if m_path.exists() and not args.smoke:
                dt = json.loads(m_path.read_text(encoding="utf-8"))["training"]["total_sec"]
            else:
                cmd = [
                    py, "train_model1.py",
                    "--tag", "v2", "--variant", "femto", "--mode", mode,
                    "--imbalance", "sampler", "--image-size", args.image_size,
                    "--epochs", str(epochs), "--warmup-epochs", "1",
                    "--patience", "0", "--val-only", "--out-prefix", prefix, "--resume",
                    *extra_flags,
                ]
                if args.smoke:
                    cmd.append("--smoke")
                dt = run_cmd(cmd, logger)
            if not args.smoke:
                rows.append(collect_probe_row(name, {"image_size": args.image_size, "mode": mode}, m_path, dt))
        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    elif args.step == "C":
        configs = [
            ("femto", {}),
            ("pico", {}),
        ]
        if args.only:
            configs = [c for c in configs if c[0] in args.only]
        out_csv = metrics_dir / "capacity_probe.csv"
        rows = []
        for variant, _ in configs:
            prefix = f"probes/stepC_{variant}_{args.image_size}"
            m_path = config.OUTPUT_DIR / f"{prefix}_metrics.json"
            if m_path.exists() and not args.smoke:
                dt = json.loads(m_path.read_text(encoding="utf-8"))["training"]["total_sec"]
            else:
                cmd = [
                    py, "train_model1.py",
                    "--tag", "v2", "--variant", variant, "--mode", "finetune",
                    "--imbalance", "sampler", "--image-size", args.image_size,
                    "--epochs", str(epochs), "--warmup-epochs", "1",
                    "--patience", "0", "--val-only", "--out-prefix", prefix, "--resume",
                    *recipe_flags(args.recipe),
                ]
                if args.smoke:
                    cmd.append("--smoke")
                dt = run_cmd(cmd, logger)
            if not args.smoke:
                rows.append(collect_probe_row(variant, {"image_size": args.image_size, "recipe": args.recipe}, m_path, dt))
        if not args.smoke and out_csv.exists() and args.only:
            existing = {r["probe"]: r for r in csv.DictReader(open(out_csv, encoding="utf-8"))}
            for r in rows:
                existing[r["probe"]] = r
            rows = [existing[k] for k in ("femto", "pico") if k in existing]
        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
