import torch.nn as nn
import torchvision.models as models

# 4. Model Adapters for Tabular Input
# ============================
def get_model(model_name, input_dim=30):
    """
    Replace first conv layer with a linear projection for tabular data
    """
    # Simple embedding for tabular data
    embedding = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 512),
        nn.ReLU()
    )

    if model_name == "ResNet18":
        base = models.resnet18(weights=None)
        base.fc = nn.Linear(512, 1)
        model = nn.Sequential(embedding, base.fc)

    elif model_name == "ResNet50":
        base = models.resnet50(weights=None)
        base.fc = nn.Linear(2048, 1)
        model = nn.Sequential(embedding, base.fc)

    elif model_name == "VGG16":
        base = models.vgg16(weights=None)
        base.classifier[-1] = nn.Linear(4096, 1)
        model = nn.Sequential(embedding, base.classifier[-1])

    elif model_name == "DenseNet121":
        base = models.densenet121(weights=None)
        base.classifier = nn.Linear(1024, 1)
        model = nn.Sequential(embedding, base.classifier)

    elif model_name == "MobileNetV2":
        base = models.mobilenet_v2(weights=None)
        base.classifier[-1] = nn.Linear(1280, 1)
        model = nn.Sequential(embedding, base.classifier[-1])

    elif model_name == "EfficientNetB0":
        base = models.efficientnet_b0(weights=None)
        base.classifier[-1] = nn.Linear(1280, 1)
        model = nn.Sequential(embedding, base.classifier[-1])

    elif model_name == "InceptionV3":
        base = models.inception_v3(weights=None)
        base.fc = nn.Linear(2048, 1)
        model = nn.Sequential(embedding, base.fc)

    elif model_name == "AlexNet":
        base = models.alexnet(weights=None)
        base.classifier[-1] = nn.Linear(4096, 1)
        model = nn.Sequential(embedding, base.classifier[-1])

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model