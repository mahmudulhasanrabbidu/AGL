# main.py
import os, time, copy
import numpy as np
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from models import get_model
from utils import prepare_loaders

# ----------------------- Losses -----------------------
bce_loss = nn.BCEWithLogitsLoss()

def my_sigmoid_r(y_pred, y_true, eps=1e-7):
    """
    Custom binary loss: sigmoid + log-loss (numerically stable w/ eps).
    Expects shapes [N,1] for both y_pred (logits) and y_true (float).
    """
    y_prob = torch.sigmoid(y_pred)
    loss = -(y_true * torch.log(y_prob + eps) + (1 - y_true) * torch.log(1 - y_prob + eps))
    return loss.mean()

LOSS_FUNCTIONS = [
    ("BCE", bce_loss),
    ("MySigmoidR", my_sigmoid_r),
]

# ----------------------- Helpers -----------------------
def maybe_binary_map(labels: torch.Tensor) -> torch.Tensor:
    """
    Turn CIFAR-100 labels (0..99) into {0,1}:
    - [0..49] -> 0
    - [50..99] -> 1
    If labels are already {0,1}, this keeps them as-is.
    """
    if labels.dtype != torch.long:
        return labels  # assume already float/binary
    if not USE_BINARY_MAPPING_FOR_CIFAR100:
        return labels
    return (labels >= 50).long()

def to_bce_targets(labels: torch.Tensor) -> torch.Tensor:
    """
    BCE targets must be float and match shape [N,1].
    Input can be {0,1} ints or float probs [0,1] with shape [N] or [N,1].
    """
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    return labels.float()

def evaluate_binary(all_logits: list, all_labels: list):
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

def train_one_run(model_name: str, loss_name: str, loss_fn, train_loader, val_loader, epochs: int):
    """
    Train a single (model, loss) pair from a fixed initial checkpoint so
    each loss starts from identical weights (fair comparison), but trains independently.
    """
    # Build a single base model, then deep-copy for this run
    base = get_model(model_name, num_classes=NUM_CLASSES, pretrained=PRETRAINED, aux_logits=AUX_LOGITS).to(DEVICE)
    model = copy.deepcopy(base)  # independent instance
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    loss_history = []
    metrics = defaultdict(list)

    start = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(DEVICE)
            if NUM_CLASSES == 1:
                # Binary path
                y = maybe_binary_map(y).to(DEVICE)
                y = to_bce_targets(y)  # [N,1] float
            else:
                # Multiclass path (NOTE: not used for BCE/custom)
                y = y.to(DEVICE).long()

            logits = model(x)

            if NUM_CLASSES == 1 and logits.ndim == 2 and logits.size(1) == 1:
                # expected shape [N,1]
                pass
            elif NUM_CLASSES == 1 and logits.ndim == 1:
                # some heads may return [N]; expand to [N,1]
                logits = logits.unsqueeze(1)

            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        loss_history.append(running_loss / max(1, len(train_loader)))

        # -------- validation (binary path) --------
        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(DEVICE)
                if NUM_CLASSES == 1:
                    yv = maybe_binary_map(y_val).to(DEVICE)
                    yv = to_bce_targets(yv)
                else:
                    yv = y_val.to(DEVICE).long()

                lv = model(x_val)
                if NUM_CLASSES == 1 and lv.ndim == 1:
                    lv = lv.unsqueeze(1)

                if NUM_CLASSES == 1:
                    all_logits.extend(lv.detach().cpu().numpy().reshape(-1, 1))
                    all_labels.extend(yv.detach().cpu().numpy().reshape(-1, 1))
                else:
                    # (not used here)
                    pass

        if NUM_CLASSES == 1:
            acc, prec, rec, f1, auc = evaluate_binary(all_logits, all_labels)
            metrics["accuracy"].append(acc)
            metrics["precision"].append(prec)
            metrics["recall"].append(rec)
            metrics["f1"].append(f1)
            metrics["auc"].append(auc)

        print(f"[{loss_name}] {model_name} | epoch {epoch+1:03d}/{epochs} "
              f"| train_loss={loss_history[-1]:.4f}"
              + (f" | val_acc={acc:.4f} auc={auc:.4f}" if NUM_CLASSES == 1 else ""))

    elapsed = time.time() - start
    return elapsed, loss_history, metrics

def train_with_multiple_loss_functions(model_name: str, train_loader, val_loader, epochs: int):
    time_results = {}
    loss_histories = {}
    metric_histories = {}

    for loss_name, loss_fn in LOSS_FUNCTIONS:
        elapsed, loss_hist, metrics = train_one_run(
            model_name=model_name,
            loss_name=loss_name,
            loss_fn=loss_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs
        )
        time_results[loss_name] = elapsed
        loss_histories[loss_name] = loss_hist
        metric_histories[loss_name] = metrics

        # -------- save results --------
        out_dir = os.path.join(SAVE_DIR, model_name, loss_name)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "time.npy"), np.array(elapsed))
        np.save(os.path.join(out_dir, "loss.npy"), np.array(loss_hist))
        for metric, vals in metrics.items():
            np.save(os.path.join(out_dir, f"{metric}.npy"), np.array(vals))

        print(f"[{loss_name}] {model_name} finished in {elapsed:.2f}s → saved to {out_dir}")

    return time_results, loss_histories, metric_histories

