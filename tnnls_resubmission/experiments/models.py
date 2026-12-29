"""Model architectures for Tabular, Vision, and Text benchmarks.

Every model outputs raw 1D logits (shape ``(B,)``) without a trailing Sigmoid
so all loss functions consume identical logits in float32.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class TabularMLP(nn.Module):
    """3-hidden-layer MLP with BatchNorm, ReLU, and Dropout for tabular classification."""

    def __init__(self, in_dim: int, hidden_dims=(256, 128, 64), dropout: float = 0.2) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


class CifarResNet18(nn.Module):
    """ResNet-18 adapted for native 32x32 CIFAR-10 images (3x3 stem, no maxpool)."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Linear(backbone.fc.in_features, 1)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).view(-1)


class PretrainedVisionModel(nn.Module):
    """ImageNet-pretrained ResNet-18 or EfficientNet-B0 with a binary linear head."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True) -> None:
        super().__init__()
        key = backbone_name.lower()
        if key == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            net.fc = nn.Linear(net.fc.in_features, 1)
        elif key in ("efficientnet_b0", "effnet_b0"):
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
        else:
            raise ValueError(f"Unsupported vision backbone: {backbone_name}")
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


class TransformerBinaryClassifier(nn.Module):
    """Pretrained BERT or DistilBERT binary classifier returning raw logits."""

    def __init__(self, hf_model_name: str = "bert-base-uncased", dropout: float = 0.1) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(hf_model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token pooling works consistently across BERT and DistilBERT
        cls_repr = out.last_hidden_state[:, 0, :]
        return self.head(self.dropout(cls_repr)).view(-1)


class BiLSTMClassifier(nn.Module):
    """2-layer Bidirectional LSTM classifier using WordPiece token embeddings."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Keep cuDNN multi-layer BiLSTM in FP32 to avoid cuDNN BF16 RNN kernel edge cases
        with torch.amp.autocast(device_type=input_ids.device.type, enabled=False):
            emb = self.dropout(self.embedding(input_ids))
            out, _ = self.lstm(emb)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.head(self.dropout(pooled)).view(-1)


def build_model(
    domain: str,
    model_name: str,
    in_dim: int = 0,
    vocab_size: int = 30522,
    pad_idx: int = 0,
    pretrained: bool = True,
) -> nn.Module:
    """Factory creating a fresh model instance by domain and architecture name."""
    d = domain.lower()
    m = model_name.lower()
    if d == "tabular":
        return TabularMLP(in_dim=in_dim)
    if d == "vision":
        if m == "cifar_resnet18":
            return CifarResNet18()
        if m in ("resnet18", "efficientnet_b0", "effnet_b0"):
            return PretrainedVisionModel(backbone_name=m, pretrained=pretrained)
    if d == "text":
        if m == "bert":
            return TransformerBinaryClassifier("bert-base-uncased")
        if m == "distilbert":
            return TransformerBinaryClassifier("distilbert-base-uncased")
        if m == "bilstm":
            return BiLSTMClassifier(vocab_size=vocab_size, pad_idx=pad_idx)
    raise ValueError(f"Unsupported domain/model combination: {domain}/{model_name}")
