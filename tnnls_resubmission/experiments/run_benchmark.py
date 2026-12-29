"""Resumable 3-seed GPU benchmark runner for IEEE TNNLS AGL R1 experiments.

Example commands (from tnnls_resubmission/):
  python experiments/run_benchmark.py --smoke-test
  python experiments/run_benchmark.py --suite all --seeds 42 123 456 --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_loaders import (
    DatasetWrapper,
    TokenizedTextDataset,
    apply_label_noise,
    load_dataset_splits,
    select_imbalanced_indices,
)
from losses import ALL_LOSSES, PRIMARY_LOSSES, build_loss
from metrics import compute_all_metrics, find_optimal_threshold
from models import build_model

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"

# Canonical per-dataset specs: (domain, models, epochs, lr, weight_decay, batch_size, select_metric)
MAIN_SPECS: Dict[str, Dict[str, Any]] = {
    "adult": {
        "domain": "tabular",
        "models": ["mlp"],
        "epochs": 40,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "select_metric": "f1",
    },
    "cdc_diabetes": {
        "domain": "tabular",
        "models": ["mlp"],
        "epochs": 40,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 512,
        "select_metric": "pr_auc",
    },
    "creditcard": {
        "domain": "tabular",
        "models": ["mlp"],
        "epochs": 40,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 512,
        "select_metric": "pr_auc",
    },
    "cats_dogs": {
        "domain": "vision",
        "models": ["resnet18", "efficientnet_b0"],
        "epochs": 10,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "select_metric": "f1",
    },
    "pcam": {
        "domain": "vision",
        "models": ["resnet18", "efficientnet_b0"],
        "epochs": 5,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "select_metric": "f1",
    },
    "celeba": {
        "domain": "vision",
        "models": ["resnet18", "efficientnet_b0"],
        "epochs": 5,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "select_metric": "pr_auc",
    },
    "sst2": {
        "domain": "text",
        "models": ["bert", "distilbert", "bilstm"],
        "epochs": {"bert": 3, "distilbert": 3, "bilstm": 15},
        "lr": {"bert": 2e-5, "distilbert": 2e-5, "bilstm": 1e-3},
        "weight_decay": 0.01,
        "batch_size": {"bert": 32, "distilbert": 32, "bilstm": 64},
        "select_metric": "f1",
    },
    "imdb": {
        "domain": "text",
        "models": ["bert", "distilbert", "bilstm"],
        "epochs": {"bert": 3, "distilbert": 3, "bilstm": 15},
        "lr": {"bert": 2e-5, "distilbert": 2e-5, "bilstm": 1e-3},
        "weight_decay": 0.01,
        "batch_size": {"bert": 32, "distilbert": 32, "bilstm": 64},
        "select_metric": "f1",
    },
    "civil_comments": {
        "domain": "text",
        "models": ["bert", "distilbert", "bilstm"],
        "epochs": {"bert": 3, "distilbert": 3, "bilstm": 15},
        "lr": {"bert": 2e-5, "distilbert": 2e-5, "bilstm": 1e-3},
        "weight_decay": 0.01,
        "batch_size": {"bert": 32, "distilbert": 32, "bilstm": 64},
        "select_metric": "pr_auc",
    },
}


def seed_everything(seed: int) -> None:
    """Reset all RNGs so every loss starts from bit-identical init and batch order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _seed_worker(worker_id: int) -> None:
    """Deterministically seed Python/NumPy RNG inside multi-worker DataLoaders."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _snapshot_state_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Clone model state_dict onto CPU RAM to avoid duplicating GPU VRAM."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Crash-safe atomic JSON write so interrupted runs never break --resume."""
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _resolve_param(val, model_name: str):
    if isinstance(val, dict):
        return val[model_name]
    return val


def _warmup_cosine_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linearly ramp 0.1->1.0 over warmup_steps, then cosine-decay to 0.01."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return 0.1 + 0.9 * (float(step + 1) / float(warmup_steps))
    rem = max(total_steps - warmup_steps, 1)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(rem)))
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _warmup_cosine_factor(s, warmup_steps, total_steps),
    )


def _unpack_batch(batch, device: torch.device):
    if isinstance(batch, dict):
        return (
            {
                "input_ids": batch["input_ids"].to(device, non_blocking=True),
                "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
            },
            batch["label"].to(device, non_blocking=True),
            True,
        )
    x, y = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), False


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    agl_eps: Optional[float] = None,
    cal_mode: str = "agl",
    opt_threshold: Optional[float] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []

    for batch in loader:
        inputs, y, is_text = _unpack_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**inputs) if is_text else model(inputs)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        probs_all.append(probs)
        labels_all.append(y.float().cpu().numpy())

    y_prob = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(labels_all, axis=0)
    metrics_dict = compute_all_metrics(
        y_true,
        y_prob,
        opt_threshold=opt_threshold,
        agl_eps=agl_eps,
        cal_mode=cal_mode,
    )
    return metrics_dict, y_true, y_prob


def run_single_experiment(
    suite: str,
    dataset_name: str,
    domain: str,
    model_name: str,
    loss_name: str,
    seed: int,
    train_ds,
    val_ds,
    test_ds,
    meta: Dict[str, Any],
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    select_metric: str,
    setting_tag: str,
    agl_eps: float = 0.01,
    pos_weight: float = 1.0,
    optimizer_name: str = "adamw",
    num_workers: int = 4,
    resume: bool = True,
    pretrained: bool = True,
) -> Dict[str, Any]:
    """Train one (dataset, model, loss, setting, seed) configuration and evaluate test."""
    out_dir = RESULTS_ROOT / suite
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{dataset_name}__{model_name}__{loss_name}__{setting_tag}__seed{seed}"
    out_json = out_dir / f"{run_id}.json"
    if resume and out_json.exists():
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"  [WARN] Corrupt checkpoint {out_json.name}; rerunning.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Strict seed lock immediately before DataLoader/Model/Optimizer init
    seed_everything(seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    pin = device.type == "cuda"
    nw = 0 if domain in ("tabular", "text") else num_workers
    eval_nw = min(nw, 2) if nw > 0 else 0
    drop_last = len(train_ds) >= batch_size

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=dl_gen,
        num_workers=nw,
        worker_init_fn=_seed_worker if nw > 0 else None,
        pin_memory=pin,
        persistent_workers=nw > 0,
        drop_last=drop_last,
    )
    # Avoid persistent workers on val/test to prevent 3x forked RAM bloat on 16 GB hosts
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=eval_nw,
        pin_memory=pin,
        persistent_workers=False,
    )

    model = build_model(
        domain=domain,
        model_name=model_name,
        in_dim=meta.get("in_dim", 0),
        vocab_size=meta.get("vocab_size", 30522),
        pad_idx=meta.get("pad_idx", 0),
        pretrained=pretrained,
    ).to(device)

    criterion = build_loss(loss_name, pos_weight=pos_weight, eps=agl_eps).to(device)
    opt_key = optimizer_name.lower()
    if opt_key == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_key == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif opt_key == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    total_steps = max(epochs * max(len(train_loader), 1), 1)
    warmup_frac = 0.10 if (domain == "text" and model_name in ("bert", "distilbert")) else 0.05
    warmup_steps = int(round(warmup_frac * total_steps))
    scheduler = _make_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    best_score = -1.0
    best_epoch = 0
    best_state = _snapshot_state_cpu(model)
    train_loss_curve: List[float] = []
    val_score_curve: List[float] = []
    skipped_nan_batches = 0
    t0 = time.perf_counter()

    effective_eps = 0.05 if loss_name == "agl_05" else agl_eps
    eval_eps = effective_eps if loss_name in ("agl", "agl_05", "bce_eps") else None
    cal_mode = "bce_eps" if loss_name == "bce_eps" else "agl"
    log_every = max(1, epochs // 5)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            inputs, y, is_text = _unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**inputs) if is_text else model(inputs)
            # Keep loss calculation strictly in float32
            loss = criterion(logits.float(), y.float())
            if not torch.isfinite(loss):
                skipped_nan_batches += 1
                scheduler.step()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1

        avg_loss = (running_loss / n_batches) if n_batches > 0 else float("nan")
        train_loss_curve.append(avg_loss)

        val_metrics, _, _ = _evaluate(
            model, val_loader, device, use_bf16=use_bf16, agl_eps=eval_eps, cal_mode=cal_mode
        )
        score = float(val_metrics.get(select_metric, val_metrics["f1"]))
        if np.isnan(score):
            score = float(val_metrics["f1"])
        val_score_curve.append(score)

        # Never allow a NaN-diverged checkpoint (sanitized to p=0.5) to overwrite a healthy model
        if (not val_metrics["had_nan"]) and np.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = _snapshot_state_cpu(model)

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"  [{loss_name}|s{seed}] ep {epoch:02d}/{epochs} | "
                f"loss={avg_loss:.4f} | val_{select_metric}={score:.4f} | best={best_score:.4f}",
                flush=True,
            )

    elapsed_sec = time.perf_counter() - t0
    # Release train_loader workers before creating single-use test_loader
    del train_loader
    gc.collect()

    model.load_state_dict(best_state)
    _, val_y_true, val_y_prob = _evaluate(
        model, val_loader, device, use_bf16=use_bf16, agl_eps=eval_eps, cal_mode=cal_mode
    )
    opt_thresh = find_optimal_threshold(val_y_true, val_y_prob)

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=eval_nw,
        pin_memory=pin,
        persistent_workers=False,
    )
    test_metrics, _, _ = _evaluate(
        model,
        test_loader,
        device,
        use_bf16=use_bf16,
        agl_eps=eval_eps,
        cal_mode=cal_mode,
        opt_threshold=opt_thresh,
    )

    record = {
        "run_id": run_id,
        "suite": suite,
        "dataset": dataset_name,
        "domain": domain,
        "model": model_name,
        "loss": loss_name,
        "setting": setting_tag,
        "seed": seed,
        "optimizer": optimizer_name,
        "agl_eps": effective_eps if loss_name in ("agl", "agl_05", "bce_eps") else None,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "select_metric": select_metric,
        "best_val_score": best_score,
        "skipped_nan_batches": skipped_nan_batches,
        "elapsed_sec": elapsed_sec,
        "train_loss_curve": train_loss_curve,
        "val_score_curve": val_score_curve,
        "test_metrics": test_metrics,
    }

    _atomic_write_json(out_json, record)
    rebuild_suite_csv(suite)

    del model, optimizer, scheduler, val_loader, test_loader, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return record


def rebuild_suite_csv(suite: str) -> None:
    """Aggregate all per-run JSON files in ``results/<suite>/`` into summary.csv."""
    suite_dir = RESULTS_ROOT / suite
    rows = []
    for jf in sorted(suite_dir.glob("*.json")):
        try:
            with open(jf, "r", encoding="utf-8") as f:
                rec = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        tm = rec["test_metrics"]
        row = {
            "run_id": rec["run_id"],
            "suite": rec["suite"],
            "dataset": rec["dataset"],
            "domain": rec["domain"],
            "model": rec["model"],
            "loss": rec["loss"],
            "setting": rec["setting"],
            "seed": rec["seed"],
            "optimizer": rec.get("optimizer", "adamw"),
            "agl_eps": rec["agl_eps"],
            "best_epoch": rec["best_epoch"],
            "elapsed_sec": rec["elapsed_sec"],
            "final_train_loss": rec["train_loss_curve"][-1] if rec["train_loss_curve"] else np.nan,
            "accuracy": tm["accuracy"],
            "precision": tm["precision"],
            "recall": tm["recall"],
            "specificity": tm["specificity"],
            "f1": tm["f1"],
            "g_mean": tm["g_mean"],
            "opt_threshold": tm.get("opt_threshold", np.nan),
            "opt_precision": tm.get("opt_precision", np.nan),
            "opt_recall": tm.get("opt_recall", np.nan),
            "opt_f1": tm.get("opt_f1", np.nan),
            "roc_auc": tm["roc_auc"],
            "pr_auc": tm["pr_auc"],
            "brier": tm["brier"],
            "ece": tm["ece"],
            "had_nan": tm.get("had_nan", False),
            "cal_f1": tm.get("cal_f1", np.nan),
            "cal_recall": tm.get("cal_recall", np.nan),
            "cal_brier": tm.get("cal_brier", np.nan),
            "cal_ece": tm.get("cal_ece", np.nan),
        }
        rows.append(row)
    if rows:
        csv_path = suite_dir / "summary.csv"
        tmp_csv = suite_dir / "summary.csv.tmp"
        pd.DataFrame(rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)


# ---------------------------------------------------------------------------
# Suite Orchestrators
# ---------------------------------------------------------------------------

def run_main_suite(args) -> None:
    for ds_name, spec in MAIN_SPECS.items():
        if args.domain != "all" and spec["domain"] != args.domain:
            continue
        if args.datasets and ds_name not in args.datasets:
            continue
        active_models = [m for m in spec["models"] if not args.models or m in args.models]
        if not active_models:
            continue

        # Load & preprocess once per dataset (BERT/DistilBERT/BiLSTM share bert-base-uncased WordPiece)
        load_model_arg = "bert" if spec["domain"] == "text" else active_models[0]
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=load_model_arg)

        for model_name in active_models:
            epochs = _resolve_param(spec["epochs"], model_name)
            lr = _resolve_param(spec["lr"], model_name)
            bs = _resolve_param(spec["batch_size"], model_name)
            for seed in args.seeds:
                for loss_name in args.losses:
                    print(f"[MAIN] {ds_name} | {model_name} | {loss_name} | seed={seed}", flush=True)
                    run_single_experiment(
                        suite="main",
                        dataset_name=ds_name,
                        domain=spec["domain"],
                        model_name=model_name,
                        loss_name=loss_name,
                        seed=seed,
                        train_ds=train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        meta=meta,
                        epochs=epochs,
                        lr=lr,
                        weight_decay=spec["weight_decay"],
                        batch_size=bs,
                        select_metric=spec["select_metric"],
                        setting_tag=f"eps_{args.agl_eps}",
                        agl_eps=args.agl_eps,
                        pos_weight=meta["recommended_pos_weight"],
                        optimizer_name=args.optimizer,
                        num_workers=args.num_workers,
                        resume=args.resume,
                    )

        del train_ds, val_ds, test_ds
        gc.collect()


def run_calibration_suite(args) -> None:
    eps_grid = [1e-7, 1e-4, 1e-3, 1e-2, 0.03, 0.05, 0.10]
    cal_datasets = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256, "f1"),
        ("cdc_diabetes", "tabular", "mlp", 40, 1e-3, 512, "pr_auc"),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128, "f1"),
    ]
    for ds_name, domain, model_name, epochs, lr, bs, sel_metric in cal_datasets:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        for seed in args.seeds:
            # Baselines once per seed
            for base_loss in ("bce", "focal", "asl", "label_smoothing"):
                print(f"[CAL] {ds_name} | {model_name} | {base_loss} | seed={seed}", flush=True)
                run_single_experiment(
                    suite="calibration",
                    dataset_name=ds_name,
                    domain=domain,
                    model_name=model_name,
                    loss_name=base_loss,
                    seed=seed,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    test_ds=test_ds,
                    meta=meta,
                    epochs=epochs,
                    lr=lr,
                    weight_decay=1e-4,
                    batch_size=bs,
                    select_metric=sel_metric,
                    setting_tag="baseline",
                    agl_eps=0.01,
                    pos_weight=meta["recommended_pos_weight"],
                    optimizer_name=args.optimizer,
                    num_workers=args.num_workers,
                    resume=args.resume,
                )
            # AGL and BCE+eps across eps_grid
            for eps_val in eps_grid:
                for l_name in ("agl", "bce_eps"):
                    print(f"[CAL] {ds_name} | {model_name} | {l_name} eps={eps_val} | seed={seed}", flush=True)
                    run_single_experiment(
                        suite="calibration",
                        dataset_name=ds_name,
                        domain=domain,
                        model_name=model_name,
                        loss_name=l_name,
                        seed=seed,
                        train_ds=train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        meta=meta,
                        epochs=epochs,
                        lr=lr,
                        weight_decay=1e-4,
                        batch_size=bs,
                        select_metric=sel_metric,
                        setting_tag=f"eps_{eps_val:.0e}" if eps_val < 1e-2 else f"eps_{eps_val}",
                        agl_eps=eps_val,
                        pos_weight=meta["recommended_pos_weight"],
                        optimizer_name=args.optimizer,
                        num_workers=args.num_workers,
                        resume=args.resume,
                    )
        del train_ds, val_ds, test_ds
        gc.collect()


def run_imbalance_suite(args) -> None:
    ratios = [1, 10, 25, 50, 100]
    imb_losses = list(dict.fromkeys(list(args.losses) + ["agl_05"]))
    specs = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128),
    ]
    for ds_name, domain, model_name, epochs, lr, bs in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        tr_labels = meta["train_labels"]
        for ratio in ratios:
            sub_idx = select_imbalanced_indices(tr_labels, neg_to_pos_ratio=ratio, seed=42)
            sub_train_ds = DatasetWrapper(train_ds, indices=sub_idx)
            pw = min(50.0, float(ratio))
            for seed in args.seeds:
                for loss_name in imb_losses:
                    eps_here = 0.05 if loss_name == "agl_05" else args.agl_eps
                    print(f"[IMB 1:{ratio}] {ds_name} | {loss_name} | seed={seed}", flush=True)
                    run_single_experiment(
                        suite="imbalance",
                        dataset_name=ds_name,
                        domain=domain,
                        model_name=model_name,
                        loss_name=loss_name,
                        seed=seed,
                        train_ds=sub_train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        meta=meta,
                        epochs=epochs,
                        lr=lr,
                        weight_decay=1e-4,
                        batch_size=bs,
                        select_metric="pr_auc",
                        setting_tag=f"ratio_1to{ratio}",
                        agl_eps=eps_here,
                        pos_weight=pw,
                        optimizer_name=args.optimizer,
                        num_workers=args.num_workers,
                        resume=args.resume,
                    )
        del train_ds, val_ds, test_ds
        gc.collect()


def run_noise_suite(args) -> None:
    rates = [0.0, 0.2, 0.4]
    modes = ["asym_1to0", "symmetric", "asym_0to1"]
    noise_losses = list(dict.fromkeys(list(args.losses) + ["sce", "label_smoothing", "agl_05"]))
    specs = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128),
    ]
    for ds_name, domain, model_name, epochs, lr, bs in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        tr_labels = meta["train_labels"]
        for mode in modes:
            for rate in rates:
                if rate == 0.0 and mode != "asym_1to0":
                    continue  # 0% clean baseline is shared across modes
                noisy_y = apply_label_noise(tr_labels, noise_rate=rate, mode=mode, seed=42)
                noisy_train_ds = DatasetWrapper(train_ds, label_override=noisy_y)
                tag = "clean" if rate == 0.0 else f"{mode}_{int(round(rate * 100))}pct"
                for seed in args.seeds:
                    for loss_name in noise_losses:
                        eps_here = 0.05 if loss_name == "agl_05" else args.agl_eps
                        print(f"[NOISE {tag}] {ds_name} | {loss_name} | seed={seed}", flush=True)
                        run_single_experiment(
                            suite="noise",
                            dataset_name=ds_name,
                            domain=domain,
                            model_name=model_name,
                            loss_name=loss_name,
                            seed=seed,
                            train_ds=noisy_train_ds,
                            val_ds=val_ds,
                            test_ds=test_ds,
                            meta=meta,
                            epochs=epochs,
                            lr=lr,
                            weight_decay=1e-4,
                            batch_size=bs,
                            select_metric="f1",
                            setting_tag=tag,
                            agl_eps=eps_here,
                            pos_weight=meta["recommended_pos_weight"],
                            optimizer_name=args.optimizer,
                            num_workers=args.num_workers,
                            resume=args.resume,
                        )
        del train_ds, val_ds, test_ds
        gc.collect()


def run_optimizer_suite(args) -> None:
    """Verify AGL vs. baselines across AdamW, SGD+Momentum, and RMSProp."""
    optimizers = [("adamw", 1e-3), ("sgd", 1e-2), ("rmsprop", 1e-3)]
    specs = [
        ("adult", "tabular", "mlp", 40, 256),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 128),
    ]
    for ds_name, domain, model_name, epochs, bs in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        for opt_name, lr in optimizers:
            for seed in args.seeds:
                for loss_name in args.losses:
                    print(f"[OPT {opt_name}] {ds_name} | {loss_name} | seed={seed}", flush=True)
                    run_single_experiment(
                        suite="optimizer",
                        dataset_name=ds_name,
                        domain=domain,
                        model_name=model_name,
                        loss_name=loss_name,
                        seed=seed,
                        train_ds=train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        meta=meta,
                        epochs=epochs,
                        lr=lr,
                        weight_decay=1e-4,
                        batch_size=bs,
                        select_metric="f1",
                        setting_tag=f"opt_{opt_name}",
                        agl_eps=args.agl_eps,
                        pos_weight=meta["recommended_pos_weight"],
                        optimizer_name=opt_name,
                        num_workers=args.num_workers,
                        resume=args.resume,
                    )
        del train_ds, val_ds, test_ds
        gc.collect()


def run_smoke_test() -> None:
    """Fast synthetic check verifying all losses, optimizers, domains, AMP BF16, and CSV export."""
    print("=== Running TNNLS Benchmark Smoke Test ===", flush=True)
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(512, 16)).astype(np.float32)
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0).astype(np.float32)
    X_va = rng.normal(size=(128, 16)).astype(np.float32)
    y_va = (X_va[:, 0] + 0.5 * X_va[:, 1] > 0).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
    meta = {"in_dim": 16}

    smoke_losses = list(dict.fromkeys(list(ALL_LOSSES) + ["agl_05"]))
    for loss_name in smoke_losses:
        rec = run_single_experiment(
            suite="smoke_test",
            dataset_name="synthetic",
            domain="tabular",
            model_name="mlp",
            loss_name=loss_name,
            seed=42,
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=val_ds,
            meta=meta,
            epochs=2,
            lr=1e-2,
            weight_decay=1e-4,
            batch_size=64,
            select_metric="f1",
            setting_tag="smoke",
            agl_eps=0.02,
            pos_weight=1.0,
            num_workers=0,
            resume=False,
        )
        tm = rec["test_metrics"]
        assert not np.isnan(rec["train_loss_curve"][-1]), f"NaN loss for {loss_name}"
        assert not tm["had_nan"], f"NaN test predictions for {loss_name}"
        assert "opt_f1" in tm and np.isfinite(tm["opt_f1"]), f"Missing opt_f1 for {loss_name}"
        if loss_name in ("agl", "agl_05", "bce_eps"):
            assert "cal_ece" in tm and np.isfinite(tm["cal_ece"]), f"Missing cal_ece for {loss_name}"
        print(
            f"  [OK] {loss_name:16s} | loss={rec['train_loss_curve'][-1]:.4f} | "
            f"F1={tm['f1']:.3f} | opt_F1={tm['opt_f1']:.3f} | ECE={tm['ece']:.4f}",
            flush=True,
        )

    for opt_name in ("sgd", "rmsprop"):
        rec = run_single_experiment(
            suite="smoke_test",
            dataset_name="synthetic",
            domain="tabular",
            model_name="mlp",
            loss_name="agl",
            seed=42,
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=val_ds,
            meta=meta,
            epochs=2,
            lr=1e-2,
            weight_decay=1e-4,
            batch_size=64,
            select_metric="f1",
            setting_tag=f"smoke_{opt_name}",
            agl_eps=0.02,
            pos_weight=1.0,
            optimizer_name=opt_name,
            num_workers=0,
            resume=False,
        )
        assert not np.isnan(rec["train_loss_curve"][-1]), f"NaN loss for {opt_name}"
        print(f"  [OK] opt={opt_name:12s} | loss={rec['train_loss_curve'][-1]:.4f}", flush=True)

    # Verify Vision (CifarResNet18) and Text (BiLSTM) paths under CUDA/BF16 autocast
    img_tr = torch.randn(64, 3, 32, 32)
    img_y_tr = torch.randint(0, 2, (64,)).float()
    img_va = torch.randn(32, 3, 32, 32)
    img_y_va = torch.randint(0, 2, (32,)).float()
    rec_vis = run_single_experiment(
        suite="smoke_test",
        dataset_name="synthetic_vis",
        domain="vision",
        model_name="cifar_resnet18",
        loss_name="agl",
        seed=42,
        train_ds=TensorDataset(img_tr, img_y_tr),
        val_ds=TensorDataset(img_va, img_y_va),
        test_ds=TensorDataset(img_va, img_y_va),
        meta={},
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=32,
        select_metric="f1",
        setting_tag="smoke_vis",
        agl_eps=0.01,
        num_workers=0,
        resume=False,
    )
    assert not np.isnan(rec_vis["train_loss_curve"][-1]), "NaN loss for CifarResNet18"
    print(f"  [OK] vision/cifar_resnet18 | loss={rec_vis['train_loss_curve'][-1]:.4f}", flush=True)

    tok_ids_tr = torch.randint(1, 100, (64, 24))
    tok_mask_tr = torch.ones((64, 24), dtype=torch.long)
    tok_y_tr = rng.integers(0, 2, size=(64,))
    tok_ids_va = torch.randint(1, 100, (32, 24))
    tok_mask_va = torch.ones((32, 24), dtype=torch.long)
    tok_y_va = rng.integers(0, 2, size=(32,))
    rec_txt = run_single_experiment(
        suite="smoke_test",
        dataset_name="synthetic_txt",
        domain="text",
        model_name="bilstm",
        loss_name="agl",
        seed=42,
        train_ds=TokenizedTextDataset(tok_ids_tr, tok_mask_tr, tok_y_tr),
        val_ds=TokenizedTextDataset(tok_ids_va, tok_mask_va, tok_y_va),
        test_ds=TokenizedTextDataset(tok_ids_va, tok_mask_va, tok_y_va),
        meta={"vocab_size": 128, "pad_idx": 0},
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=32,
        select_metric="f1",
        setting_tag="smoke_txt",
        agl_eps=0.01,
        num_workers=0,
        resume=False,
    )
    assert not np.isnan(rec_txt["train_loss_curve"][-1]), "NaN loss for BiLSTM"
    print(f"  [OK] text/bilstm           | loss={rec_txt['train_loss_curve'][-1]:.4f}", flush=True)
    print("Smoke test passed cleanly. Logs written to results/smoke_test/summary.csv", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="IEEE TNNLS AGL R1 Benchmark Runner")
    p.add_argument("--suite", choices=["main", "calibration", "imbalance", "noise", "optimizer", "all"], default="main")
    p.add_argument("--domain", choices=["tabular", "vision", "text", "all"], default="all")
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--losses", nargs="*", default=PRIMARY_LOSSES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--agl-eps", type=float, default=0.01)
    p.add_argument("--optimizer", choices=["adamw", "sgd", "rmsprop"], default="adamw")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
        return

    if args.suite in ("main", "all"):
        run_main_suite(args)
    if args.suite in ("calibration", "all"):
        run_calibration_suite(args)
    if args.suite in ("imbalance", "all"):
        run_imbalance_suite(args)
    if args.suite in ("noise", "all"):
        run_noise_suite(args)
    if args.suite in ("optimizer", "all"):
        run_optimizer_suite(args)


if __name__ == "__main__":
    main()
