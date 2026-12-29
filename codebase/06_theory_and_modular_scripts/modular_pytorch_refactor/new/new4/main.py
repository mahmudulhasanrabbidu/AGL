import os
import time
import copy
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Callable

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# from models import get_model
# from utils import prepare_loaders
from models import *
from utils import *

__all__ = [
    "train_with_multiple_loss_functions",
    "train_one_run",
    "evaluate_binary",
    "maybe_binary_map",
    "to_bce_targets",
]

# ----------------------- Helper functions (reusable) -----------------------
def maybe_binary_map(labels: torch.Tensor, use_binary_mapping: bool) -> torch.Tensor:
    """
    If using CIFAR-100 but want binary, map classes [0..49]->0, [50..99]->1.
    If labels are already float/binary, they pass through unchanged.
    """
    if not use_binary_mapping:
        return labels
    if labels.dtype != torch.long:
        return labels  # assume already float or {0,1}
    return (labels >= 50).long()

def to_bce_targets(labels: torch.Tensor) -> torch.Tensor:
    """Ensure BCE targets are float with shape [N,1]."""
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    return labels.float()

def evaluate_binary(all_logits: List[float], all_labels: List[float]) -> Tuple[float, float, float, float, float]:
    """Compute binary metrics from raw logits and labels."""
    probs = torch.sigmoid(torch.tensor(all_logits)).numpy().reshape(-1)
    labels = np.array(all_labels).reshape(-1)
    bin_preds = (probs > 0.5).astype(int)

    acc  = accuracy_score(labels, bin_preds)
    prec = precision_score(labels, bin_preds, zero_division=0)
    rec  = recall_score(labels, bin_preds, zero_division=0)
    f1   = f1_score(labels, bin_preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")
    return acc, prec, rec, f1, auc

def train_one_run(
    model_name: str,
    loss_name: str,
    loss_fn,
    train_loader,
    val_loader,
    *,
    device: torch.device,
    num_classes: int,
    pretrained: bool,
    aux_logits: bool,
    epochs: int,
    use_binary_mapping: bool,
    lr: float = 1e-3,
    log_every: int = 1,   # <— NEW: print every N iterations
):
    """
    Train one (model, loss) pair from the same random init (fair) and return:
    elapsed_time, loss_history, metrics_history (dict).
    Also prints batch-level metrics every `log_every` iterations.
    """
    base = get_model(model_name, num_classes=num_classes, pretrained=pretrained, aux_logits=aux_logits).to(device)
    model = copy.deepcopy(base)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    metrics = defaultdict(list)

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        running = 0.0

        for it, (xb, yb) in enumerate(train_loader, start=1):
            xb = xb.to(device)
            if num_classes == 1:
                yb = maybe_binary_map(yb, use_binary_mapping).to(device)
                yb = to_bce_targets(yb)  # [N,1] float
            else:
                yb = yb.to(device).long()

            logits = model(xb)
            if num_classes == 1 and logits.ndim == 1:
                logits = logits.unsqueeze(1)

            loss = loss_fn(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()

            # -------- print every `log_every` iterations (batch-level metrics) --------
            if (it % log_every == 0) and (num_classes == 1):
                # compute batch metrics on the fly
                batch_logits = logits.detach().cpu().numpy().reshape(-1, 1)
                batch_labels = yb.detach().cpu().numpy().reshape(-1, 1)
                acc, _, _, f1, _ = evaluate_binary(batch_logits, batch_labels)
                print(f"[{loss_name}] {model_name} | epoch {epoch+1}/{epochs} "
                      f"| iter {it:05d} | loss={loss.item():.4f} | acc={acc:.4f} | f1={f1:.4f}")

        loss_history.append(running / max(1, len(train_loader)))

        # ---- validation (binary path) ----
        model.eval()
        if num_classes == 1:
            all_logits, all_labels = [], []
            with torch.no_grad():
                for xv, yv in val_loader:
                    xv = xv.to(device)
                    yv = maybe_binary_map(yv, use_binary_mapping).to(device)
                    yv = to_bce_targets(yv)
                    lv = model(xv)
                    if lv.ndim == 1: lv = lv.unsqueeze(1)
                    all_logits.extend(lv.detach().cpu().numpy().reshape(-1, 1))
                    all_labels.extend(yv.detach().cpu().numpy().reshape(-1, 1))

            acc, prec, rec, f1, auc = evaluate_binary(all_logits, all_labels)
            metrics["accuracy"].append(acc)
            metrics["precision"].append(prec)
            metrics["recall"].append(rec)
            metrics["f1"].append(f1)
            metrics["auc"].append(auc)

        print(f"[{loss_name}] {model_name} | epoch {epoch+1:03d}/{epochs} "
              f"| train_loss={loss_history[-1]:.4f}"
              + (f" | val_acc={metrics['accuracy'][-1]:.4f} auc={metrics['auc'][-1]:.4f}" if num_classes == 1 else ""))

    elapsed = time.time() - t0
    return elapsed, loss_history, metrics


def train_with_multiple_loss_functions(
    model_name: str,
    train_loader,
    val_loader,
    *,
    loss_functions,
    device: torch.device,
    num_classes: int,
    pretrained: bool,
    aux_logits: bool,
    epochs: int,
    save_dir: str,
    use_binary_mapping: bool,
    lr: float = 1e-3,
    log_every: int = 5,   # <— NEW
):
    os.makedirs(save_dir, exist_ok=True)

    time_results, loss_histories, metric_histories = {}, {}, {}

    for loss_name, loss_fn in loss_functions:
        elapsed, loss_hist, metrics = train_one_run(
            model_name=model_name,
            loss_name=loss_name,
            loss_fn=loss_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_classes=num_classes,
            pretrained=pretrained,
            aux_logits=aux_logits,
            epochs=epochs,
            use_binary_mapping=use_binary_mapping,
            lr=lr,
            log_every=log_every,   # <— pass through
        )

        time_results[loss_name] = elapsed
        loss_histories[loss_name] = loss_hist
        metric_histories[loss_name] = metrics

        out_dir = os.path.join(save_dir, model_name, loss_name)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "time.npy"), np.array(elapsed))
        np.save(os.path.join(out_dir, "loss.npy"), np.array(loss_hist))
        for metric, vals in metrics.items():
            np.save(os.path.join(out_dir, f"{metric}.npy"), np.array(vals))

        print(f"[{loss_name}] {model_name} finished in {elapsed:.2f}s → saved to {out_dir}")

    return time_results, loss_histories, metric_histories

# # ----------------------- Optional: CLI entry -----------------------
# if __name__ == "__main__":
#     # Minimal runnable example (you can ignore if using the notebook).
#     DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     MODEL_NAMES = ["ResNet18"]
#     NUM_CLASSES = 1
#     PRETRAINED = False
#     AUX_LOGITS = False
#     EPOCHS = 1
#     BATCH_SIZE = 64
#     NUM_WORKERS = 2
#     SAVE_DIR = "training_results_uci"
#     USE_BINARY_MAPPING_FOR_CIFAR100 = True

#     # Define losses here (BCE + example custom)
#     bce_loss = nn.BCEWithLogitsLoss()
#     def my_sigmoid_r(y_pred, y_true, eps=1e-7):
#         y_prob = torch.sigmoid(y_pred)
#         loss = -(y_true * torch.log(y_prob + eps) + (1 - y_true) * torch.log(1 - y_prob + eps))
#         return loss.mean()
#     LOSS_FUNCTIONS = [("BCE", bce_loss), ("MySigmoidR", my_sigmoid_r)]

#     for model_name in MODEL_NAMES:
#         train_loader, val_loader, _ = prepare_loaders(
#             batch_size=BATCH_SIZE, model_name=model_name, num_workers=NUM_WORKERS, download=True,
#         )
#         train_with_multiple_loss_functions(
#             model_name=model_name,
#             train_loader=train_loader,
#             val_loader=val_loader,
#             loss_functions=LOSS_FUNCTIONS,
#             device=DEVICE,
#             num_classes=NUM_CLASSES,
#             pretrained=PRETRAINED,
#             aux_logits=AUX_LOGITS,
#             epochs=EPOCHS,
#             save_dir=SAVE_DIR,
#             use_binary_mapping=USE_BINARY_MAPPING_FOR_CIFAR100,
#         )
