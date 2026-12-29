# models.py
import torch.nn as nn
import torchvision.models as models

__all__ = ["get_model", "get_input_size"]

# Target input size per model (HxW). Use this to size your transforms.
_INPUT_SIZE = {
    "ResNet18": 224,
    "ResNet50": 224,
    "VGG16": 224,
    "DenseNet121": 224,
    "MobileNetV2": 224,
    "EfficientNetB0": 224,
    "InceptionV3": 299,  # Important: Inception expects 299x299
    "AlexNet": 224,
}

def get_input_size(model_name: str) -> int:
    """Return required square input size (e.g., 224 or 299) for this model."""
    if model_name not in _INPUT_SIZE:
        raise ValueError(f"Unknown model name: {model_name}")
    return _INPUT_SIZE[model_name]

def get_model(
    name: str,
    num_classes: int = 1,   # CIFAR-100 by default; set to 1 for binary + BCEWithLogitsLoss
    pretrained: bool = False,  # Keep False to compare losses from identical random init
    aux_logits: bool = False,  # If you plan to use Inception's aux head during training
    dropout: float = 0.2,      # Applied on architectures that have Dropout in classifier
):
    """
    Build a fresh model instance with its final layer adapted to `num_classes`.
    NOTE: Use get_input_size(name) to resize your dataset accordingly (299 for InceptionV3).
    """
    if name == "ResNet18":
        model = models.resnet18(weights=None if not pretrained else models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "ResNet50":
        model = models.resnet50(weights=None if not pretrained else models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "VGG16":
        model = models.vgg16(weights=None if not pretrained else models.VGG16_Weights.DEFAULT)
        # Optional: adjust dropout inside VGG classifier head
        if isinstance(model.classifier[5], nn.Dropout):
            model.classifier[5].p = dropout
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    elif name == "DenseNet121":
        model = models.densenet121(weights=None if not pretrained else models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    elif name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None if not pretrained else models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif name == "EfficientNetB0":
        model = models.efficientnet_b0(weights=None if not pretrained else models.EfficientNet_B0_Weights.DEFAULT)
        # EfficientNet classifier: [Dropout, Linear]
        if isinstance(model.classifier[0], nn.Dropout):
            model.classifier[0].p = dropout
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif name == "InceptionV3":
        # Make sure your dataloader provides 299x299 images for this model
        model = models.inception_v3(
            weights=None if not pretrained else models.Inception_V3_Weights.DEFAULT,
            aux_logits=aux_logits
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        # If aux head is enabled, resize it too
        if aux_logits and hasattr(model, "AuxLogits") and hasattr(model.AuxLogits, "fc"):
            model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)

    elif name == "AlexNet":
        model = models.alexnet(weights=None if not pretrained else models.AlexNet_Weights.DEFAULT)
        # AlexNet has Dropout at classifier[2] and [5]
        for idx in (2, 5):
            if isinstance(model.classifier[idx], nn.Dropout):
                model.classifier[idx].p = dropout
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model

