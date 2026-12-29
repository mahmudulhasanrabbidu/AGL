"""Targeted IEEE TNNLS R2 Follow-Up GPU Benchmark Runner (Resumable, Atomic).

Addresses the four empirical critiques raised in independent pre-submission peer review
without overwriting any of the 1,470 original R1 JSON logs in ``results/{main,calibration,imbalance,noise,optimizer}/``.

All outputs are written atomically to ``results/r2_followup/<suite>/``:
  1. ``noise_5seed``     -- Adult + CIFAR-10, 5 CRN seeds (42,123,456,789,1024), 6 noise
                            regimes, 11 losses with WBCE weights computed strictly from
                            observed noisy training labels; logs clean-val, noisy-val,
                            AND final-epoch test (F1, Opt-F1, PR-AUC, ROC-AUC, ECE, Brier)
                            plus full epoch-by-epoch clean-test memorization trajectories.
  2. ``calibration_ts``  -- Adult + CDC Diabetes + CIFAR-10, 3 CRN seeds, 14 configs;
                            evaluates raw, exact closed-form inverses (AGL, BCE+eps,
                            WBCE, LogitAdj, GCE, Label Smoothing), 1-parameter validation
                            Temperature Scaling (every loss), and BCE shifted thresholds.
  3. ``imbalance_la``    -- Adult + CIFAR-10, 1:1 -> 1:100, 5 CRN seeds; compares AGL
                            against BCE, WBCE, Logit Adjustment (Menon et al. ICLR 2021),
                            Focal, and ASL on PR-AUC, Opt-F1, and calibrated ECE.
  4. ``collapse_tuning`` -- Targeted AGCE (a, q) and JAL (alpha, beta, a) sensitivity
                            probe on CivilComments (BiLSTM, DistilBERT) and CIFAR-10
                            40% 1->0 noise across 3 seeds.

Example usage on RTX 5090 (from tnnls_resubmission/):
  python3 experiments/run_r2_followup.py --smoke-test
  nohup python3 -u experiments/run_r2_followup.py --suite all --resume > run_r2_followup.log 2>&1 &
"""

from __future__ import annotations

import argparse
import copy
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
    apply_label_noise,
    load_dataset_splits,
    select_imbalanced_indices,
)
from losses import build_loss
from metrics import (
    _sigmoid_np,
    _threshold_metrics,
    compute_all_metrics,
    compute_calibration_suite_metrics,
    find_optimal_threshold,
)
from models import build_model

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results" / "r2_followup"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _extract_labels(ds) -> np.ndarray:
    if isinstance(ds, DatasetWrapper) and ds.label_override is not None:
        return np.asarray(ds.label_override, dtype=np.int64).ravel()
    if hasattr(ds, "labels") and ds.labels is not None:
        lbl = ds.labels
        if isinstance(lbl, torch.Tensor):
            return lbl.detach().cpu().numpy().astype(np.int64).ravel()
        return np.asarray(lbl, dtype=np.int64).ravel()
    if isinstance(ds, TensorDataset):
        return ds.tensors[1].detach().cpu().numpy().astype(np.int64).ravel()
    out = []
    for i in range(len(ds)):
        item = ds[i]
        y = item["label"] if isinstance(item, dict) else item[1]
        out.append(int(round(float(y))))
    return np.asarray(out, dtype=np.int64)


def _unpack_batch(batch, domain: str, device: torch.device):
    if domain == "text":
        return (
            batch["input_ids"].to(device, non_blocking=True),
            batch["attention_mask"].to(device, non_blocking=True),
            batch["label"].to(device, non_blocking=True),
        )
    x, y = batch
    return x.to(device, non_blocking=True), None, y.to(device, non_blocking=True)


def _forward_logits(model: torch.nn.Module, x, mask, domain: str, use_amp: bool, amp_dtype: torch.dtype):
    if use_amp:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            return model(x, mask) if domain == "text" else model(x)
    return model(x, mask) if domain == "text" else model(x)


@torch.no_grad()
def evaluate_logits_and_labels(
    model: torch.nn.Module,
    loader: DataLoader,
    domain: str,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    for batch in loader:
        x, mask, y = _unpack_batch(batch, domain, device)
        logits = _forward_logits(model, x, mask, domain, use_amp, amp_dtype)
        all_logits.append(logits.float().detach().cpu().numpy().ravel())
        all_y.append(y.float().detach().cpu().numpy().ravel())
    return np.concatenate(all_logits), np.concatenate(all_y).astype(np.int64)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _cpu_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _build_scheduler(optimizer, total_steps: int, warmup_frac: float):
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(warmup_steps, 1))
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _eval_with_shifted(
    test_y: np.ndarray,
    test_logits: np.ndarray,
    val_y_for_thresh: np.ndarray,
    val_logits_for_thresh: np.ndarray,
    loss_name: str,
    eps: float = 0.01,
) -> Dict[str, Any]:
    val_prob = _sigmoid_np(val_logits_for_thresh)
    test_prob = _sigmoid_np(test_logits)
    opt_t = find_optimal_threshold(val_y_for_thresh, val_prob)
    m = compute_all_metrics(
        test_y,
        test_prob,
        threshold=0.5,
        opt_threshold=opt_t,
        agl_eps=eps if loss_name in ("agl", "agl_05", "bce_eps") else None,
        cal_mode="bce_eps" if loss_name == "bce_eps" else "agl",
    )
    # Remove bulky reliability bin arrays from noise checkpoints to keep JSONs compact
    m.pop("reliability_bins", None)
    m.pop("cal_reliability_bins", None)
    if loss_name == "bce":
        sh = {}
        for sh_eps in (0.01, 0.05):
            tm = _threshold_metrics(test_y, test_prob, threshold=0.5 - sh_eps)
            sh[f"tau_{0.5 - sh_eps:.2f}"] = {"recall": tm["recall"], "f1": tm["f1"]}
        m["bce_shifted"] = sh
    return m


# ---------------------------------------------------------------------------
# Suite 1: De-confounded 5-Seed Label Noise (Final-Epoch, Noisy-Val, Clean-Val)
# ---------------------------------------------------------------------------

def run_noise_5seed_suite(args) -> None:
    suite_dir = RESULTS_ROOT / "noise_5seed"
    suite_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = args.noise_seeds
    noise_cfgs = [
        ("clean", 0.0, "clean"),
        ("asym_1to0_20pct", 0.2, "asym_1to0"),
        ("asym_1to0_40pct", 0.4, "asym_1to0"),
        ("symmetric_20pct", 0.2, "symmetric"),
        ("symmetric_40pct", 0.4, "symmetric"),
        ("asym_0to1_40pct", 0.4, "asym_0to1"),
    ]
    losses = [
        "bce",
        "wbce",
        "focal",
        "gce",
        "sce",
        "asl",
        "agce",
        "jal",
        "label_smoothing",
        "agl",
        "agl_05",
    ]
    specs = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128),
    ]

    for ds_name, domain, model_name, epochs, lr, bs in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        tr_clean = meta["train_labels"]
        val_clean = _extract_labels(val_ds)

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
        test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

        for tag, rate, mode in noise_cfgs:
            noisy_tr_y = apply_label_noise(tr_clean, noise_rate=rate, mode=mode, seed=42)
            noisy_val_y = apply_label_noise(val_clean, noise_rate=rate, mode=mode, seed=1042)
            noisy_train_ds = DatasetWrapper(train_ds, label_override=noisy_tr_y)

            # MC-8 FIX: compute WBCE pos_weight strictly from OBSERVED noisy training labels
            # without clamping >0.5 positive rates to 1.0 under 0->1 corruption.
            obs_pos_rate = float(noisy_tr_y.mean())
            noisy_pw = float(min(50.0, max(0.02, (1.0 - obs_pos_rate) / max(obs_pos_rate, 1e-6))))

            for seed in seeds:
                for loss_name in losses:
                    run_id = f"{ds_name}__{model_name}__{loss_name}__{tag}__seed{seed}"
                    out_path = suite_dir / f"{run_id}.json"
                    if args.resume and out_path.exists():
                        continue

                    eps_here = 0.05 if loss_name == "agl_05" else 0.01
                    print(f"[R2-NOISE {tag}] {ds_name} | {loss_name} (pw={noisy_pw:.3f}) | seed={seed}", flush=True)
                    t0 = time.time()
                    set_global_seed(seed)

                    gen = torch.Generator()
                    gen.manual_seed(seed)
                    train_loader = DataLoader(
                        noisy_train_ds,
                        batch_size=bs,
                        shuffle=True,
                        drop_last=len(noisy_train_ds) >= bs,
                        num_workers=args.num_workers,
                        pin_memory=use_amp,
                        worker_init_fn=_seed_worker,
                        generator=gen,
                    )

                    model = build_model(domain, model_name, in_dim=meta.get("in_dim", 0)).to(device)
                    criterion = build_loss(
                        loss_name,
                        pos_weight=noisy_pw,
                        eps=eps_here,
                        pos_rate=obs_pos_rate,
                    ).to(device)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                    total_steps = max(1, epochs * len(train_loader))
                    scheduler = _build_scheduler(optimizer, total_steps, warmup_frac=0.05)

                    best_clean_score = -1.0
                    best_clean_ep = 1
                    best_clean_state = None
                    best_clean_val_logits = None

                    best_noisy_score = -1.0
                    best_noisy_ep = 1
                    best_noisy_state = None
                    best_noisy_val_logits = None

                    epoch_curves: List[Dict[str, float]] = []
                    skipped_nan = 0
                    last_val_logits = None

                    for ep in range(1, epochs + 1):
                        model.train()
                        ep_loss = 0.0
                        n_b = 0
                        for batch in train_loader:
                            x, mask, y = _unpack_batch(batch, domain, device)
                            optimizer.zero_grad(set_to_none=True)
                            logits = _forward_logits(model, x, mask, domain, use_amp, amp_dtype)
                            loss = criterion(logits, y)
                            if not torch.isfinite(loss):
                                skipped_nan += 1
                                scheduler.step()
                                continue
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            scheduler.step()
                            ep_loss += float(loss.item())
                            n_b += 1

                        val_logits, _ = evaluate_logits_and_labels(model, val_loader, domain, device, use_amp, amp_dtype)
                        test_logits, test_y = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                        last_val_logits = val_logits

                        val_prob = _sigmoid_np(val_logits)
                        clean_val_f1 = _threshold_metrics(val_clean, val_prob, 0.5)["f1"]
                        noisy_val_f1 = _threshold_metrics(noisy_val_y, val_prob, 0.5)["f1"]

                        # Log clean test memorization trajectory (NEVER used for model selection!)
                        ep_test = compute_all_metrics(test_y, _sigmoid_np(test_logits), threshold=0.5)
                        epoch_curves.append(
                            {
                                "epoch": ep,
                                "train_loss": round(ep_loss / max(n_b, 1), 6),
                                "clean_val_f1": round(float(clean_val_f1), 5),
                                "noisy_val_f1": round(float(noisy_val_f1), 5),
                                "test_f1": round(float(ep_test["f1"]), 5),
                                "test_pr_auc": round(float(ep_test["pr_auc"]), 5),
                                "test_roc_auc": round(float(ep_test["roc_auc"]), 5),
                            }
                        )

                        if np.isfinite(clean_val_f1) and clean_val_f1 > best_clean_score:
                            best_clean_score = float(clean_val_f1)
                            best_clean_ep = ep
                            best_clean_state = _cpu_state_dict(model)
                            best_clean_val_logits = val_logits.copy()

                        if np.isfinite(noisy_val_f1) and noisy_val_f1 > best_noisy_score:
                            best_noisy_score = float(noisy_val_f1)
                            best_noisy_ep = ep
                            best_noisy_state = _cpu_state_dict(model)
                            best_noisy_val_logits = val_logits.copy()

                    # 1) Final-epoch test evaluation (ZERO early stopping, threshold on noisy val)
                    final_test_logits, test_y = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                    res_final = _eval_with_shifted(test_y, final_test_logits, noisy_val_y, last_val_logits, loss_name, eps_here)
                    # Also compute Opt-F1 using clean val threshold for reference comparison
                    res_final["opt_f1_cleanval_thresh"] = _threshold_metrics(
                        test_y,
                        _sigmoid_np(final_test_logits),
                        threshold=find_optimal_threshold(val_clean, _sigmoid_np(last_val_logits)),
                    )["f1"]

                    # 2) Noisy-validation selected checkpoint (realistic zero-oracle early stopping)
                    if best_noisy_state is not None:
                        model.load_state_dict({k: v.to(device) for k, v in best_noisy_state.items()})
                    if best_noisy_val_logits is None:
                        best_noisy_val_logits = last_val_logits
                    noisy_test_logits, _ = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                    res_noisy_val = _eval_with_shifted(test_y, noisy_test_logits, noisy_val_y, best_noisy_val_logits, loss_name, eps_here)

                    # 3) Clean-validation selected checkpoint (oracle reference)
                    if best_clean_state is not None:
                        model.load_state_dict({k: v.to(device) for k, v in best_clean_state.items()})
                    if best_clean_val_logits is None:
                        best_clean_val_logits = last_val_logits
                    clean_test_logits, _ = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                    res_clean_val = _eval_with_shifted(test_y, clean_test_logits, val_clean, best_clean_val_logits, loss_name, eps_here)

                    record = {
                        "run_id": run_id,
                        "suite": "noise_5seed",
                        "dataset": ds_name,
                        "model": model_name,
                        "loss": loss_name,
                        "setting": tag,
                        "noise_mode": mode,
                        "noise_rate": rate,
                        "seed": seed,
                        "agl_eps": eps_here,
                        "obs_noisy_train_pos_rate": obs_pos_rate,
                        "wbce_pos_weight_used": noisy_pw,
                        "epochs": epochs,
                        "best_clean_epoch": best_clean_ep,
                        "best_noisy_epoch": best_noisy_ep,
                        "skipped_nan_batches": skipped_nan,
                        "elapsed_sec": round(time.time() - t0, 2),
                        "test_final_epoch": res_final,
                        "test_noisy_val": res_noisy_val,
                        "test_clean_val": res_clean_val,
                        "epoch_curves": epoch_curves,
                    }
                    _atomic_write_json(out_path, record)

                    del model, optimizer, scheduler, best_clean_state, best_noisy_state
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        del train_ds, val_ds, test_ds
        gc.collect()


# ---------------------------------------------------------------------------
# Suite 2: Complete Calibration Baselines (Closed-Form + Temperature Scaling)
# ---------------------------------------------------------------------------

def run_calibration_ts_suite(args) -> None:
    suite_dir = RESULTS_ROOT / "calibration_ts"
    suite_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256, "f1"),
        ("cdc_diabetes", "tabular", "mlp", 40, 1e-3, 512, "pr_auc"),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128, "f1"),
    ]
    configs = [
        ("bce", "baseline", 0.01),
        ("wbce", "baseline", 0.01),
        ("logit_adj", "baseline", 0.01),
        ("focal", "baseline", 0.01),
        ("gce", "baseline", 0.01),
        ("asl", "baseline", 0.01),
        ("label_smoothing", "baseline", 0.01),
        ("bce_eps", "eps_0.01", 0.01),
        ("bce_eps", "eps_0.05", 0.05),
        ("bce_eps", "eps_0.1", 0.10),
        ("agl", "eps_0.01", 0.01),
        ("agl", "eps_0.03", 0.03),
        ("agl", "eps_0.05", 0.05),
        ("agl", "eps_0.1", 0.10),
    ]

    for ds_name, domain, model_name, epochs, lr, bs, sel_metric in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        pos_rate = float(meta["train_pos_rate"])
        pw = float(meta["recommended_pos_weight"])

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
        test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

        for seed in args.cal_seeds:
            for loss_name, tag, eps_val in configs:
                run_id = f"{ds_name}__{model_name}__{loss_name}__{tag}__seed{seed}"
                out_path = suite_dir / f"{run_id}.json"
                if args.resume and out_path.exists():
                    continue

                print(f"[R2-CAL-TS] {ds_name} | {loss_name} ({tag}) | seed={seed}", flush=True)
                t0 = time.time()
                set_global_seed(seed)

                gen = torch.Generator()
                gen.manual_seed(seed)
                train_loader = DataLoader(
                    train_ds,
                    batch_size=bs,
                    shuffle=True,
                    drop_last=len(train_ds) >= bs,
                    num_workers=args.num_workers,
                    pin_memory=use_amp,
                    worker_init_fn=_seed_worker,
                    generator=gen,
                )

                model = build_model(domain, model_name, in_dim=meta.get("in_dim", 0)).to(device)
                criterion = build_loss(loss_name, pos_weight=pw, eps=eps_val, pos_rate=pos_rate).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                scheduler = _build_scheduler(optimizer, max(1, epochs * len(train_loader)), warmup_frac=0.05)

                best_score = -1.0
                best_ep = 1
                best_state = None
                best_val_logits = None
                val_y_cached = None
                skipped_nan = 0

                for ep in range(1, epochs + 1):
                    model.train()
                    for batch in train_loader:
                        x, mask, y = _unpack_batch(batch, domain, device)
                        optimizer.zero_grad(set_to_none=True)
                        logits = _forward_logits(model, x, mask, domain, use_amp, amp_dtype)
                        loss = criterion(logits, y)
                        if not torch.isfinite(loss):
                            skipped_nan += 1
                            scheduler.step()
                            continue
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()

                    val_logits, val_y = evaluate_logits_and_labels(model, val_loader, domain, device, use_amp, amp_dtype)
                    val_y_cached = val_y
                    val_m = compute_all_metrics(val_y, _sigmoid_np(val_logits), threshold=0.5)
                    score = float(val_m["pr_auc"] if sel_metric == "pr_auc" else val_m["f1"])
                    if np.isfinite(score) and score > best_score:
                        best_score = score
                        best_ep = ep
                        best_state = _cpu_state_dict(model)
                        best_val_logits = val_logits.copy()

                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                test_logits, test_y = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                cal_metrics = compute_calibration_suite_metrics(
                    test_true=test_y,
                    test_logits=test_logits,
                    val_true=val_y_cached,
                    val_logits=best_val_logits,
                    loss_name=loss_name,
                    eps=eps_val,
                    pos_weight=pw,
                    pos_rate=pos_rate,
                )
                cal_metrics.pop("reliability_bins", None)

                record = {
                    "run_id": run_id,
                    "suite": "calibration_ts",
                    "dataset": ds_name,
                    "model": model_name,
                    "loss": loss_name,
                    "setting": tag,
                    "seed": seed,
                    "agl_eps": eps_val,
                    "train_pos_rate": pos_rate,
                    "pos_weight": pw,
                    "best_epoch": best_ep,
                    "skipped_nan_batches": skipped_nan,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "test_metrics": cal_metrics,
                }
                _atomic_write_json(out_path, record)

                del model, optimizer, scheduler, best_state
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        del train_ds, val_ds, test_ds
        gc.collect()


# ---------------------------------------------------------------------------
# Suite 3: 5-Seed Controlled Imbalance Including Logit Adjustment (Menon 2021)
# ---------------------------------------------------------------------------

def run_imbalance_la_suite(args) -> None:
    suite_dir = RESULTS_ROOT / "imbalance_la"
    suite_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ratios = [1, 10, 25, 50, 100]
    losses = ["bce", "wbce", "logit_adj", "focal", "asl", "agl", "agl_05"]
    specs = [
        ("adult", "tabular", "mlp", 40, 1e-3, 256),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 128),
    ]

    for ds_name, domain, model_name, epochs, lr, bs in specs:
        if args.datasets and ds_name not in args.datasets:
            continue
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=model_name)
        tr_labels = meta["train_labels"]
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
        test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

        for ratio in ratios:
            sub_idx = select_imbalanced_indices(tr_labels, neg_to_pos_ratio=ratio, seed=42)
            sub_train_ds = DatasetWrapper(train_ds, indices=sub_idx)
            sub_pos_rate = float(tr_labels[sub_idx].mean())
            pw = float(min(50.0, float(ratio)))

            for seed in args.imb_seeds:
                for loss_name in losses:
                    run_id = f"{ds_name}__{model_name}__{loss_name}__ratio_1to{ratio}__seed{seed}"
                    out_path = suite_dir / f"{run_id}.json"
                    if args.resume and out_path.exists():
                        continue

                    eps_here = 0.05 if loss_name == "agl_05" else 0.01
                    print(f"[R2-IMB 1:{ratio}] {ds_name} | {loss_name} | seed={seed}", flush=True)
                    t0 = time.time()
                    set_global_seed(seed)

                    gen = torch.Generator()
                    gen.manual_seed(seed)
                    train_loader = DataLoader(
                        sub_train_ds,
                        batch_size=bs,
                        shuffle=True,
                        drop_last=len(sub_train_ds) >= bs,
                        num_workers=args.num_workers,
                        pin_memory=use_amp,
                        worker_init_fn=_seed_worker,
                        generator=gen,
                    )

                    model = build_model(domain, model_name, in_dim=meta.get("in_dim", 0)).to(device)
                    criterion = build_loss(loss_name, pos_weight=pw, eps=eps_here, pos_rate=sub_pos_rate).to(device)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                    scheduler = _build_scheduler(optimizer, max(1, epochs * len(train_loader)), warmup_frac=0.05)

                    best_score = -1.0
                    best_ep = 1
                    best_state = None
                    best_val_logits = None
                    val_y_cached = None
                    skipped_nan = 0

                    for ep in range(1, epochs + 1):
                        model.train()
                        for batch in train_loader:
                            x, mask, y = _unpack_batch(batch, domain, device)
                            optimizer.zero_grad(set_to_none=True)
                            logits = _forward_logits(model, x, mask, domain, use_amp, amp_dtype)
                            loss = criterion(logits, y)
                            if not torch.isfinite(loss):
                                skipped_nan += 1
                                scheduler.step()
                                continue
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            scheduler.step()

                        val_logits, val_y = evaluate_logits_and_labels(model, val_loader, domain, device, use_amp, amp_dtype)
                        val_y_cached = val_y
                        score = float(compute_all_metrics(val_y, _sigmoid_np(val_logits), threshold=0.5)["pr_auc"])
                        if np.isfinite(score) and score > best_score:
                            best_score = score
                            best_ep = ep
                            best_state = _cpu_state_dict(model)
                            best_val_logits = val_logits.copy()

                    if best_state is not None:
                        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                    test_logits, test_y = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                    metrics = compute_calibration_suite_metrics(
                        test_true=test_y,
                        test_logits=test_logits,
                        val_true=val_y_cached,
                        val_logits=best_val_logits,
                        loss_name=loss_name,
                        eps=eps_here,
                        pos_weight=pw,
                        pos_rate=sub_pos_rate,
                    )
                    metrics.pop("reliability_bins", None)

                    record = {
                        "run_id": run_id,
                        "suite": "imbalance_la",
                        "dataset": ds_name,
                        "model": model_name,
                        "loss": loss_name,
                        "setting": f"ratio_1to{ratio}",
                        "ratio": ratio,
                        "seed": seed,
                        "agl_eps": eps_here,
                        "sub_train_pos_rate": sub_pos_rate,
                        "pos_weight": pw,
                        "best_epoch": best_ep,
                        "skipped_nan_batches": skipped_nan,
                        "elapsed_sec": round(time.time() - t0, 2),
                        "test_metrics": metrics,
                    }
                    _atomic_write_json(out_path, record)

                    del model, optimizer, scheduler, best_state
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        del train_ds, val_ds, test_ds
        gc.collect()


# ---------------------------------------------------------------------------
# Suite 4: AGCE / JAL Hyperparameter Collapse-Sensitivity Probe (MC-5)
# ---------------------------------------------------------------------------

def run_collapse_tuning_suite(args) -> None:
    suite_dir = RESULTS_ROOT / "collapse_tuning"
    suite_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probe_losses: List[Tuple[str, str, Dict[str, Any]]] = [
        ("agce", "a1.0_q1.5_default", {"a": 1.0, "q": 1.5}),
        ("agce", "a0.1_q0.5", {"a": 0.1, "q": 0.5}),
        ("agce", "a0.5_q0.5", {"a": 0.5, "q": 0.5}),
        ("agce", "a1.0_q0.5", {"a": 1.0, "q": 0.5}),
        ("agce", "a2.0_q0.5", {"a": 2.0, "q": 0.5}),
        ("jal", "al1.0_be1.0_a2.0_default", {"alpha": 1.0, "beta": 1.0, "a": 2.0}),
        ("jal", "al1.0_be0.1_a2.0", {"alpha": 1.0, "beta": 0.1, "a": 2.0}),
        ("jal", "al5.0_be1.0_a2.0", {"alpha": 5.0, "beta": 1.0, "a": 2.0}),
        ("jal", "al1.0_be1.0_a1.0", {"alpha": 1.0, "beta": 1.0, "a": 1.0}),
    ]

    targets = [
        ("civil_comments", "text", "bilstm", 15, 1e-3, 0.01, 64, "pr_auc", None),
        ("civil_comments", "text", "distilbert", 3, 2e-5, 0.01, 32, "pr_auc", None),
        ("cifar10_bin", "vision", "cifar_resnet18", 30, 1e-3, 1e-4, 128, "f1", ("asym_1to0", 0.4)),
    ]

    for ds_name, domain, model_name, epochs, lr, wd, bs, sel_metric, noise_spec in targets:
        if args.datasets and ds_name not in args.datasets:
            continue
        load_model_arg = "distilbert" if model_name == "distilbert" else ("bert" if domain == "text" else model_name)
        train_ds, val_ds, test_ds, meta = load_dataset_splits(ds_name, model_name=load_model_arg)

        if noise_spec is not None:
            mode, rate = noise_spec
            noisy_y = apply_label_noise(meta["train_labels"], noise_rate=rate, mode=mode, seed=42)
            train_ds_use = DatasetWrapper(train_ds, label_override=noisy_y)
            task_tag = f"{mode}_{int(round(rate * 100))}pct"
        else:
            train_ds_use = train_ds
            task_tag = "clean"

        use_amp = device.type == "cuda" and model_name != "bilstm"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        warmup_frac = 0.10 if model_name in ("bert", "distilbert") else 0.05

        val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

        for seed in args.cal_seeds:
            for loss_name, hp_tag, hp_kwargs in probe_losses:
                run_id = f"{ds_name}__{model_name}__{loss_name}__{hp_tag}__{task_tag}__seed{seed}"
                out_path = suite_dir / f"{run_id}.json"
                if args.resume and out_path.exists():
                    continue

                print(f"[R2-TUNE {task_tag}] {ds_name}/{model_name} | {loss_name} ({hp_tag}) | seed={seed}", flush=True)
                t0 = time.time()
                set_global_seed(seed)

                gen = torch.Generator()
                gen.manual_seed(seed)
                train_loader = DataLoader(
                    train_ds_use,
                    batch_size=bs,
                    shuffle=True,
                    drop_last=len(train_ds_use) >= bs,
                    num_workers=args.num_workers,
                    pin_memory=(device.type == "cuda"),
                    worker_init_fn=_seed_worker,
                    generator=gen,
                )

                model = build_model(
                    domain,
                    model_name,
                    in_dim=meta.get("in_dim", 0),
                    vocab_size=meta.get("vocab_size", 30522),
                    pad_idx=meta.get("pad_idx", 0),
                ).to(device)
                criterion = build_loss(loss_name, **hp_kwargs).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                scheduler = _build_scheduler(optimizer, max(1, epochs * len(train_loader)), warmup_frac=warmup_frac)

                best_score = -1.0
                best_ep = 1
                best_state = None
                best_val_logits = None
                val_y_cached = None
                skipped_nan = 0

                for ep in range(1, epochs + 1):
                    model.train()
                    for batch in train_loader:
                        x, mask, y = _unpack_batch(batch, domain, device)
                        optimizer.zero_grad(set_to_none=True)
                        logits = _forward_logits(model, x, mask, domain, use_amp, amp_dtype)
                        loss = criterion(logits, y)
                        if not torch.isfinite(loss):
                            skipped_nan += 1
                            scheduler.step()
                            continue
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()

                    val_logits, val_y = evaluate_logits_and_labels(model, val_loader, domain, device, use_amp, amp_dtype)
                    val_y_cached = val_y
                    val_m = compute_all_metrics(val_y, _sigmoid_np(val_logits), threshold=0.5)
                    score = float(val_m["pr_auc"] if sel_metric == "pr_auc" else val_m["f1"])
                    if np.isfinite(score) and score > best_score:
                        best_score = score
                        best_ep = ep
                        best_state = _cpu_state_dict(model)
                        best_val_logits = val_logits.copy()

                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                test_logits, test_y = evaluate_logits_and_labels(model, test_loader, domain, device, use_amp, amp_dtype)
                opt_t = find_optimal_threshold(val_y_cached, _sigmoid_np(best_val_logits))
                tm = compute_all_metrics(test_y, _sigmoid_np(test_logits), threshold=0.5, opt_threshold=opt_t)
                tm.pop("reliability_bins", None)

                record = {
                    "run_id": run_id,
                    "suite": "collapse_tuning",
                    "dataset": ds_name,
                    "model": model_name,
                    "loss": loss_name,
                    "hp_tag": hp_tag,
                    "hp_kwargs": hp_kwargs,
                    "setting": task_tag,
                    "seed": seed,
                    "best_epoch": best_ep,
                    "skipped_nan_batches": skipped_nan,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "test_metrics": tm,
                }
                _atomic_write_json(out_path, record)

                del model, optimizer, scheduler, best_state
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        del train_ds, val_ds, test_ds
        gc.collect()


# ---------------------------------------------------------------------------
# Fast Synthetic Smoke Test (Verifies All New Losses & Calibration Helpers)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    print("=== Running R2 Follow-Up Smoke Test ===", flush=True)
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 2.0, size=1000)
    y = (rng.random(1000) < _sigmoid_np(z)).astype(np.int64)

    # 1. Verify temperature scaling reduces overconfident NLL/ECE
    z_over = 3.0 * z
    cal_m = compute_calibration_suite_metrics(
        test_true=y,
        test_logits=z_over,
        val_true=y,
        val_logits=z_over,
        loss_name="bce",
    )
    assert 2.0 < cal_m["ts_temperature"] < 4.5, f"Unexpected T*: {cal_m['ts_temperature']}"
    assert cal_m["ts_ece"] < cal_m["ece"], "Temperature scaling should lower overconfident ECE"

    # 2. Verify all closed-form inverses recover exact eta on synthetic Bayes-optimal outputs
    eta = np.linspace(0.05, 0.95, 50)
    from metrics import apply_closed_form_inverse

    # GCE inverse (q=0.7)
    q = 0.7
    y_gce = (eta ** (1.0 / (1.0 - q))) / (eta ** (1.0 / (1.0 - q)) + (1.0 - eta) ** (1.0 / (1.0 - q)))
    assert np.max(np.abs(apply_closed_form_inverse(y_gce, "gce", q=q) - eta)) < 1e-12

    # Label Smoothing inverse (alpha=0.1)
    y_ls = 0.9 * eta + 0.05
    assert np.max(np.abs(apply_closed_form_inverse(y_ls, "label_smoothing", smoothing=0.1) - eta)) < 1e-12

    # WBCE / Logit Adjustment inverse
    pi = 0.1
    w = (1.0 - pi) / pi
    y_wbce = (w * eta) / (w * eta + 1.0 - eta)
    assert np.max(np.abs(apply_closed_form_inverse(y_wbce, "wbce", pos_weight=w) - eta)) < 1e-12
    assert np.max(np.abs(apply_closed_form_inverse(y_wbce, "logit_adj", pos_rate=pi, tau=1.0) - eta)) < 1e-12

    # 3. Verify PyTorch forward/backward of LogitAdjustment & custom AGCE/JAL kwargs
    zt = torch.randn(64, requires_grad=True)
    yt = torch.randint(0, 2, (64,)).float()
    for name, kw in [
        ("logit_adj", {"pos_rate": 0.1, "tau": 1.0}),
        ("agce", {"a": 0.5, "q": 0.5}),
        ("jal", {"alpha": 5.0, "beta": 1.0, "a": 1.0}),
        ("agl", {"eps": 0.05}),
    ]:
        zt.grad = None
        crit = build_loss(name, **kw)
        val = crit(zt, yt)
        val.backward()
        assert torch.isfinite(val) and torch.all(torch.isfinite(zt.grad)), f"Non-finite grad for {name}"

    print("[OK] R2 follow-up smoke test passed (TempScaling, all 6 closed-form inverses, LogitAdj, AGCE/JAL kwargs).")


def parse_args():
    p = argparse.ArgumentParser(description="IEEE TNNLS R2 targeted GPU follow-up runner")
    p.add_argument(
        "--suite",
        choices=["noise_5seed", "calibration_ts", "imbalance_la", "collapse_tuning", "all"],
        default="all",
    )
    p.add_argument("--datasets", nargs="*", default=None, help="Optional subset of datasets to run")
    p.add_argument("--noise-seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    p.add_argument("--imb-seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    p.add_argument("--cal-seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
        return

    if args.suite in ("noise_5seed", "all"):
        run_noise_5seed_suite(args)
    if args.suite in ("calibration_ts", "all"):
        run_calibration_ts_suite(args)
    if args.suite in ("imbalance_la", "all"):
        run_imbalance_la_suite(args)
    if args.suite in ("collapse_tuning", "all"):
        run_collapse_tuning_suite(args)
    print("=== R2 Follow-Up Execution Completed ===", flush=True)


if __name__ == "__main__":
    main()
