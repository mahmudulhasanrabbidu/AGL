"""Unified dataset loaders and controlled imbalance/noise perturbations.

Design invariants:
  1. Train/val/test splits are deterministic and independent of benchmark seed.
  2. Normalization/preprocessing statistics are fitted on TRAIN only.
  3. Imbalance subsampling and label-noise flipping are applied to TRAIN only;
     validation and test distributions remain untouched and clean.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import warnings

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets as tv_datasets
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Controlled training-set perturbation helpers (train split ONLY)
# ---------------------------------------------------------------------------

def select_imbalanced_indices(
    labels: np.ndarray,
    neg_to_pos_ratio: int,
    seed: int = 42,
) -> np.ndarray:
    """Subsample positives to achieve exact 1:``neg_to_pos_ratio`` class balance."""
    labels = np.asarray(labels, dtype=np.int64).ravel()
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    if neg_to_pos_ratio <= 1:
        n_each = min(len(pos_idx), len(neg_idx))
        keep_pos = rng.choice(pos_idx, size=n_each, replace=False)
        keep_neg = rng.choice(neg_idx, size=n_each, replace=False)
    else:
        keep_neg = neg_idx
        target_pos = max(10, int(round(len(keep_neg) / float(neg_to_pos_ratio))))
        if target_pos < len(pos_idx):
            keep_pos = rng.choice(pos_idx, size=target_pos, replace=False)
        else:
            keep_pos = pos_idx

    merged = np.concatenate([keep_neg, keep_pos])
    rng.shuffle(merged)
    return merged


def apply_label_noise(
    labels: np.ndarray,
    noise_rate: float,
    mode: str = "symmetric",
    seed: int = 42,
) -> np.ndarray:
    """Flip training labels deterministically under symmetric or asymmetric noise."""
    labels = np.asarray(labels, dtype=np.int64).copy().ravel()
    if noise_rate <= 0.0 or mode == "clean":
        return labels

    rng = np.random.default_rng(seed)
    if mode == "symmetric":
        flip_mask = rng.random(len(labels)) < noise_rate
        labels[flip_mask] = 1 - labels[flip_mask]
    elif mode == "asym_1to0":
        pos_idx = np.where(labels == 1)[0]
        n_flip = int(round(noise_rate * len(pos_idx)))
        if n_flip > 0:
            chosen = rng.choice(pos_idx, size=n_flip, replace=False)
            labels[chosen] = 0
    elif mode == "asym_0to1":
        neg_idx = np.where(labels == 0)[0]
        n_flip = int(round(noise_rate * len(neg_idx)))
        if n_flip > 0:
            chosen = rng.choice(neg_idx, size=n_flip, replace=False)
            labels[chosen] = 1
    else:
        raise ValueError(f"Unknown label noise mode: {mode}")
    return labels


class DatasetWrapper(Dataset):
    """Lightweight wrapper applying index subsampling and optional label override."""

    def __init__(
        self,
        base: Dataset,
        indices: Optional[np.ndarray] = None,
        label_override: Optional[np.ndarray] = None,
    ) -> None:
        self.base = base
        self.indices = indices
        self.label_override = label_override

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.base)

    def __getitem__(self, idx: int):
        real_idx = int(self.indices[idx]) if self.indices is not None else idx
        item = self.base[real_idx]
        if self.label_override is None:
            return item
        new_y = torch.tensor(float(self.label_override[idx]), dtype=torch.float32)
        if isinstance(item, dict):
            copied = dict(item)
            copied["label"] = new_y
            return copied
        return item[0], new_y


# ---------------------------------------------------------------------------
# Tabular Loaders
# ---------------------------------------------------------------------------

def _split_and_scale_tabular(
    X_df: pd.DataFrame,
    y_arr: np.ndarray,
    split_seed: int = 42,
) -> Tuple[TensorDataset, TensorDataset, TensorDataset, Dict[str, Any]]:
    # One-hot encode object/category columns globally before splitting so columns match
    X_enc = pd.get_dummies(X_df, drop_first=False, dtype=np.float32)
    X_np = X_enc.to_numpy(dtype=np.float32)
    X_np = np.nan_to_num(X_np, nan=0.0, posinf=0.0, neginf=0.0)
    y_np = y_arr.astype(np.float32)

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_np, y_np, test_size=0.30, random_state=split_seed, stratify=y_np
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=split_seed, stratify=y_tmp
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_va = scaler.transform(X_va).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
    test_ds = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))

    pos_rate = float(y_tr.mean())
    pos_weight = min(50.0, max(1.0, (1.0 - pos_rate) / max(pos_rate, 1e-6)))
    meta = {
        "domain": "tabular",
        "in_dim": int(X_tr.shape[1]),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": pos_rate,
        "recommended_pos_weight": float(pos_weight),
        "train_labels": y_tr.astype(np.int64),
    }
    return train_ds, val_ds, test_ds, meta


def _load_adult_tabular() -> Tuple[pd.DataFrame, np.ndarray]:
    try:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml("adult", version=2, as_frame=True, data_home=str(CACHE_DIR / "openml"))
        df = bunch.data.copy()
        y = (bunch.target.astype(str).str.strip().str.rstrip(".") == ">50K").to_numpy(dtype=np.int64)
        for col in df.select_dtypes(include=["number"]).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(exclude=["number"]).columns:
            df[col] = df[col].astype(object).fillna("Unknown").astype(str)
        return df, y
    except Exception:
        fallback_csv = REPO_ROOT / "codebase" / "03_tabular_mlp" / "adult.csv"
        if not fallback_csv.exists():
            raise
        df = pd.read_csv(fallback_csv)
        target_col = "income" if "income" in df.columns else df.columns[-1]
        y = (df[target_col].astype(str).str.contains(">50K")).to_numpy(dtype=np.int64)
        df = df.drop(columns=[target_col])
        for col in df.select_dtypes(include=["number"]).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(exclude=["number"]).columns:
            df[col] = df[col].astype(object).fillna("Unknown").astype(str)
        return df, y


def _load_creditcard_tabular() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load ULB Credit Card Fraud (284,807 rows, 0.172% fraud).

    Prioritizes HuggingFace CDN mirrors (resumable & fast) because OpenML's
    150 MB ARFF download frequently drops connections and fails MD5 checks.
    """
    from datasets import load_dataset

    hf_mirrors = (
        "David-Egea/Creditcard-fraud-detection",
        "megloughney/creditcardfraud",
    )
    for hf_id in hf_mirrors:
        try:
            ds = load_dataset(hf_id, split="train", cache_dir=str(CACHE_DIR / "hf"))
            df = ds.to_pandas()
            target_col = "Class" if "Class" in df.columns else df.columns[-1]
            y_raw = df[target_col].astype(str).str.strip().str.strip("'\"")
            y = (y_raw == "1").to_numpy(dtype=np.int64)
            df = df.drop(columns=[target_col])
            return df, y
        except Exception:
            continue

    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=1597, as_frame=True, data_home=str(CACHE_DIR / "openml"))
    df = bunch.data.copy()
    y_raw = bunch.target.astype(str).str.strip().str.strip("'\"")
    y = (y_raw == "1").to_numpy(dtype=np.int64)
    return df, y


def _load_cdc_diabetes_tabular() -> Tuple[pd.DataFrame, np.ndarray]:
    cache_csv = CACHE_DIR / "cdc_diabetes.csv"
    if not cache_csv.exists():
        tmp_csv = cache_csv.with_suffix(".csv.tmp")
        try:
            url = "https://archive.ics.uci.edu/static/public/891/data.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_csv, "wb") as dst:
                dst.write(resp.read())
            os.replace(tmp_csv, cache_csv)
        except Exception:
            if tmp_csv.exists():
                tmp_csv.unlink()
            from ucimlrepo import fetch_ucirepo

            ds = fetch_ucirepo(id=891)
            df_full = pd.concat([ds.data.features, ds.data.targets], axis=1)
            df_full.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, cache_csv)

    df = pd.read_csv(cache_csv)
    target_col = "Diabetes_binary" if "Diabetes_binary" in df.columns else df.columns[0]
    y = df[target_col].to_numpy(dtype=np.int64)
    drop_cols = [c for c in (target_col, "ID", "id") if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df, y


# ---------------------------------------------------------------------------
# Vision Loaders
# ---------------------------------------------------------------------------

class HFVisionDataset(Dataset):
    """Adapter wrapping a HuggingFace image classification split for PyTorch."""

    def __init__(self, hf_split, image_key: str, label_key: str, transform, label_fn=None) -> None:
        self.ds = hf_split
        self.image_key = image_key
        self.label_key = label_key
        self.transform = transform
        self.label_fn = label_fn

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img = row[self.image_key]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        x = self.transform(img) if self.transform is not None else img
        raw_lbl = row[self.label_key]
        y_val = self.label_fn(raw_lbl) if self.label_fn is not None else int(raw_lbl)
        return x, torch.tensor(float(y_val), dtype=torch.float32)


class BinaryCifarDataset(Dataset):
    """CIFAR-10 binary subset: Cat (class 3 -> 0) vs Dog (class 5 -> 1)."""

    def __init__(self, base_cifar, indices: List[int]) -> None:
        self.base = base_cifar
        self.indices = indices
        self.labels = np.array(
            [1 if int(base_cifar.targets[i]) == 5 else 0 for i in indices],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, orig = self.base[self.indices[idx]]
        y = 1.0 if int(orig) == 5 else 0.0
        return img, torch.tensor(y, dtype=torch.float32)


def _vision_transforms(image_size: int, is_cifar32: bool = False):
    if is_cifar32:
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return train_tf, eval_tf

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def _load_cifar10_bin(split_seed: int = 42):
    train_tf, eval_tf = _vision_transforms(32, is_cifar32=True)
    raw_train_aug = tv_datasets.CIFAR10(root=str(CACHE_DIR / "torchvision"), train=True, download=True, transform=train_tf)
    raw_train_eval = tv_datasets.CIFAR10(root=str(CACHE_DIR / "torchvision"), train=True, download=False, transform=eval_tf)
    raw_test = tv_datasets.CIFAR10(root=str(CACHE_DIR / "torchvision"), train=False, download=True, transform=eval_tf)

    catdog_idx = [i for i, t in enumerate(raw_train_aug.targets) if int(t) in (3, 5)]
    catdog_y = [1 if int(raw_train_aug.targets[i]) == 5 else 0 for i in catdog_idx]
    tr_idx, va_idx = train_test_split(catdog_idx, test_size=0.15, random_state=split_seed, stratify=catdog_y)
    te_idx = [i for i, t in enumerate(raw_test.targets) if int(t) in (3, 5)]

    train_ds = BinaryCifarDataset(raw_train_aug, tr_idx)
    val_ds = BinaryCifarDataset(raw_train_eval, va_idx)
    test_ds = BinaryCifarDataset(raw_test, te_idx)
    meta = {
        "domain": "vision",
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": float(train_ds.labels.mean()),
        "recommended_pos_weight": 1.0,
        "train_labels": train_ds.labels,
    }
    return train_ds, val_ds, test_ds, meta


def _load_cats_dogs(split_seed: int = 42):
    from datasets import load_dataset

    ds_all = load_dataset("microsoft/cats_vs_dogs", split="train", cache_dir=str(CACHE_DIR / "hf"))
    labels = np.asarray(ds_all["labels"], dtype=np.int64)
    all_idx = np.arange(len(ds_all))
    tr_idx, tmp_idx, y_tr, y_tmp = train_test_split(
        all_idx, labels, test_size=0.25, random_state=split_seed, stratify=labels
    )
    va_idx, te_idx, _, _ = train_test_split(
        tmp_idx, y_tmp, test_size=0.50, random_state=split_seed, stratify=y_tmp
    )

    train_tf, eval_tf = _vision_transforms(224)
    train_ds = HFVisionDataset(ds_all.select(tr_idx.tolist()), "image", "labels", train_tf)
    val_ds = HFVisionDataset(ds_all.select(va_idx.tolist()), "image", "labels", eval_tf)
    test_ds = HFVisionDataset(ds_all.select(te_idx.tolist()), "image", "labels", eval_tf)
    pos_rate = float(y_tr.mean())
    meta = {
        "domain": "vision",
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": pos_rate,
        "recommended_pos_weight": 1.0,
        "train_labels": y_tr,
    }
    return train_ds, val_ds, test_ds, meta


def _load_pcam():
    from datasets import load_dataset

    train_tf, eval_tf = _vision_transforms(96)
    # Prioritize zacharielegault/PatchCamelyon (~1.4 GB vs 7.6 GB for 1aurent) with identical splits
    for hf_id in ("zacharielegault/PatchCamelyon", "1aurent/PatchCamelyon", "bocchi0216/PatchCamelyon"):
        try:
            ds_dict = load_dataset(hf_id, cache_dir=str(CACHE_DIR / "hf"))
            val_key = "validation" if "validation" in ds_dict else "valid"
            lbl_key = "label" if "label" in ds_dict["train"].column_names else "labels"
            img_key = "image" if "image" in ds_dict["train"].column_names else "img"
            y_tr = np.asarray(ds_dict["train"][lbl_key], dtype=np.int64)
            train_ds = HFVisionDataset(ds_dict["train"], img_key, lbl_key, train_tf)
            val_ds = HFVisionDataset(ds_dict[val_key], img_key, lbl_key, eval_tf)
            test_ds = HFVisionDataset(ds_dict["test"], img_key, lbl_key, eval_tf)
            meta = {
                "domain": "vision",
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "test_size": len(test_ds),
                "train_pos_rate": float(y_tr.mean()),
                "recommended_pos_weight": 1.0,
                "train_labels": y_tr,
            }
            return train_ds, val_ds, test_ds, meta
        except Exception:
            continue

    train_ds = tv_datasets.PCAM(root=str(CACHE_DIR / "torchvision"), split="train", download=True, transform=train_tf)
    val_ds = tv_datasets.PCAM(root=str(CACHE_DIR / "torchvision"), split="val", download=True, transform=eval_tf)
    test_ds = tv_datasets.PCAM(root=str(CACHE_DIR / "torchvision"), split="test", download=True, transform=eval_tf)
    meta = {
        "domain": "vision",
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": 0.5,
        "recommended_pos_weight": 1.0,
        "train_labels": None,
    }
    return train_ds, val_ds, test_ds, meta


def _binarize_positive(val) -> int:
    return 1 if int(val) > 0 else 0


def _load_celeba(attr: str = "Eyeglasses"):
    from datasets import load_dataset

    train_tf, eval_tf = _vision_transforms(128)
    ds_dict = load_dataset("flwrlabs/celeba", cache_dir=str(CACHE_DIR / "hf"))
    val_key = "valid" if "valid" in ds_dict else "validation"
    y_tr = np.asarray(ds_dict["train"][attr], dtype=np.int64)
    train_ds = HFVisionDataset(ds_dict["train"], "image", attr, train_tf, label_fn=_binarize_positive)
    val_ds = HFVisionDataset(ds_dict[val_key], "image", attr, eval_tf, label_fn=_binarize_positive)
    test_ds = HFVisionDataset(ds_dict["test"], "image", attr, eval_tf, label_fn=_binarize_positive)
    pos_rate = float((y_tr > 0).mean())
    pos_weight = min(50.0, max(1.0, (1.0 - pos_rate) / max(pos_rate, 1e-6)))
    meta = {
        "domain": "vision",
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": pos_rate,
        "recommended_pos_weight": float(pos_weight),
        "train_labels": (y_tr > 0).astype(np.int64),
    }
    return train_ds, val_ds, test_ds, meta


# ---------------------------------------------------------------------------
# Text Loaders
# ---------------------------------------------------------------------------

class TokenizedTextDataset(Dataset):
    """Pre-tokenized tensor dataset for BERT, DistilBERT, and BiLSTM."""

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: np.ndarray) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
        }


def _tokenize_splits(
    train_texts: List[str],
    train_labels: np.ndarray,
    val_texts: List[str],
    val_labels: np.ndarray,
    test_texts: List[str],
    test_labels: np.ndarray,
    tokenizer_name: str,
    max_len: int,
):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    tr_enc = tok(train_texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    va_enc = tok(val_texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    te_enc = tok(test_texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")

    train_ds = TokenizedTextDataset(tr_enc["input_ids"], tr_enc["attention_mask"], train_labels)
    val_ds = TokenizedTextDataset(va_enc["input_ids"], va_enc["attention_mask"], val_labels)
    test_ds = TokenizedTextDataset(te_enc["input_ids"], te_enc["attention_mask"], test_labels)

    pos_rate = float(train_labels.mean())
    pos_weight = min(50.0, max(1.0, (1.0 - pos_rate) / max(pos_rate, 1e-6)))
    meta = {
        "domain": "text",
        "vocab_size": int(tok.vocab_size),
        "pad_idx": int(tok.pad_token_id or 0),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_pos_rate": pos_rate,
        "recommended_pos_weight": float(pos_weight),
        "train_labels": train_labels.astype(np.int64),
    }
    return train_ds, val_ds, test_ds, meta


def _stratified_indices(labels: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    idx = np.arange(len(labels))
    if len(labels) <= max_n:
        return idx
    keep_idx, _ = train_test_split(idx, train_size=max_n, random_state=seed, stratify=labels)
    return keep_idx


def _load_text_dataset(
    name: str,
    model_name: str,
    split_seed: int = 42,
):
    from datasets import load_dataset

    tok_name = "distilbert-base-uncased" if model_name == "distilbert" else "bert-base-uncased"
    cache_hf = str(CACHE_DIR / "hf")

    if name == "sst2":
        ds = load_dataset("nyu-mll/glue", "sst2", cache_dir=cache_hf)
        all_tr_txt = list(ds["train"]["sentence"])
        all_tr_y = np.asarray(ds["train"]["label"], dtype=np.int64)
        idx = np.arange(len(all_tr_txt))
        tr_i, va_i = train_test_split(idx, test_size=0.10, random_state=split_seed, stratify=all_tr_y)
        tr_txt = [all_tr_txt[i] for i in tr_i]
        va_txt = [all_tr_txt[i] for i in va_i]
        te_txt = list(ds["validation"]["sentence"])
        te_y = np.asarray(ds["validation"]["label"], dtype=np.int64)
        return _tokenize_splits(tr_txt, all_tr_y[tr_i], va_txt, all_tr_y[va_i], te_txt, te_y, tok_name, max_len=128)

    if name == "imdb":
        ds = load_dataset("stanfordnlp/imdb", cache_dir=cache_hf)
        all_tr_txt = list(ds["train"]["text"])
        all_tr_y = np.asarray(ds["train"]["label"], dtype=np.int64)
        idx = np.arange(len(all_tr_txt))
        tr_i, va_i = train_test_split(idx, test_size=0.10, random_state=split_seed, stratify=all_tr_y)
        tr_txt = [all_tr_txt[i] for i in tr_i]
        va_txt = [all_tr_txt[i] for i in va_i]
        te_txt = list(ds["test"]["text"])
        te_y = np.asarray(ds["test"]["label"], dtype=np.int64)
        return _tokenize_splits(tr_txt, all_tr_y[tr_i], va_txt, all_tr_y[va_i], te_txt, te_y, tok_name, max_len=256)

    if name == "civil_comments":
        ds = load_dataset("google/civil_comments", cache_dir=cache_hf)
        # Deterministic stratified 90k subset (60k train / 10k val / 20k test)
        # Materialize text ONLY for selected indices to avoid loading 1.8M strings in RAM.
        tr_y_all = (np.asarray(ds["train"]["toxicity"], dtype=np.float32) >= 0.5).astype(np.int64)
        va_y_all = (np.asarray(ds["validation"]["toxicity"], dtype=np.float32) >= 0.5).astype(np.int64)
        te_y_all = (np.asarray(ds["test"]["toxicity"], dtype=np.float32) >= 0.5).astype(np.int64)

        tr_keep = _stratified_indices(tr_y_all, 60_000, seed=split_seed)
        va_keep = _stratified_indices(va_y_all, 10_000, seed=split_seed)
        te_keep = _stratified_indices(te_y_all, 20_000, seed=split_seed)

        tr_txt = list(ds["train"].select(tr_keep.tolist())["text"])
        va_txt = list(ds["validation"].select(va_keep.tolist())["text"])
        te_txt = list(ds["test"].select(te_keep.tolist())["text"])
        return _tokenize_splits(
            tr_txt,
            tr_y_all[tr_keep],
            va_txt,
            va_y_all[va_keep],
            te_txt,
            te_y_all[te_keep],
            tok_name,
            max_len=160,
        )

    raise ValueError(f"Unknown text dataset: {name}")


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def load_dataset_splits(
    dataset_name: str,
    model_name: str = "mlp",
    split_seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset, Dict[str, Any]]:
    """Load clean (train, val, test, metadata) splits for a benchmark dataset."""
    key = dataset_name.lower().strip()
    if key == "adult":
        df, y = _load_adult_tabular()
        return _split_and_scale_tabular(df, y, split_seed=split_seed)
    if key == "creditcard":
        df, y = _load_creditcard_tabular()
        return _split_and_scale_tabular(df, y, split_seed=split_seed)
    if key == "cdc_diabetes":
        df, y = _load_cdc_diabetes_tabular()
        return _split_and_scale_tabular(df, y, split_seed=split_seed)
    if key == "cifar10_bin":
        return _load_cifar10_bin(split_seed=split_seed)
    if key == "cats_dogs":
        return _load_cats_dogs(split_seed=split_seed)
    if key == "pcam":
        return _load_pcam()
    if key == "celeba":
        return _load_celeba(attr="Eyeglasses")
    if key in ("sst2", "imdb", "civil_comments"):
        return _load_text_dataset(key, model_name=model_name, split_seed=split_seed)
    raise ValueError(f"Unknown dataset: {dataset_name}")
