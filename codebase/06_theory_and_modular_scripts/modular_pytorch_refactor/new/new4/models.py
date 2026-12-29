import torch.nn as nn
import torchvision.models as models

__all__ = ["get_model", "get_input_size"]

# Canonical input sizes per architecture
_INPUT_SIZE = {
    "ResNet18": 224,
    "ResNet50": 224,
    "VGG16": 224,
    "DenseNet121": 224,
    "MobileNetV2": 224,
    "EfficientNetB0": 224,
    "InceptionV3": 299,  # Inception expects 299x299
    "AlexNet": 224,
}

def get_input_size(model_name: str) -> int:
    try:
        return _INPUT_SIZE[model_name]
    except KeyError:
        raise ValueError(f"Unknown model name: {model_name}")

def get_model(
    name: str,
    num_classes: int = 1,   # 1 for binary (BCE); set 100 for CIFAR-100 multiclass
    pretrained: bool = False,
    aux_logits: bool = False,  # Only relevant for InceptionV3
    dropout: float = 0.2,      # Used where applicable (e.g., VGG, AlexNet, EfficientNet)
):
    if name == "ResNet18":
        model = models.resnet18(weights=None if not pretrained else models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "ResNet50":
        model = models.resnet50(weights=None if not pretrained else models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "VGG16":
        model = models.vgg16(weights=None if not pretrained else models.VGG16_Weights.DEFAULT)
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
        if isinstance(model.classifier[0], nn.Dropout):
            model.classifier[0].p = dropout
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif name == "InceptionV3":
        model = models.inception_v3(
            weights=None if not pretrained else models.Inception_V3_Weights.DEFAULT,
            aux_logits=aux_logits
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if aux_logits and hasattr(model, "AuxLogits") and hasattr(model.AuxLogits, "fc"):
            model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)

    elif name == "AlexNet":
        model = models.alexnet(weights=None if not pretrained else models.AlexNet_Weights.DEFAULT)
        for idx in (2, 5):  # two dropout layers
            if isinstance(model.classifier[idx], nn.Dropout):
                model.classifier[idx].p = dropout
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model
