# models.py
import torch.nn as nn
import torchvision.models as models

def get_model(name, in_channels=1):
    """
    Returns a CNN model for binary classification with correct input channels.
    """
    if name == "ResNet18":
        model = models.resnet18(weights=None)
        if in_channels != 3:
            model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 1)

    elif name == "ResNet50":
        model = models.resnet50(weights=None)
        if in_channels != 3:
            model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 1)

    elif name == "VGG16":
        model = models.vgg16(weights=None)
        if in_channels != 3:
            model.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        model.classifier[6] = nn.Linear(4096, 1)

    elif name == "DenseNet121":
        model = models.densenet121(weights=None)
        if in_channels != 3:
            model.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.classifier = nn.Linear(model.classifier.in_features, 1)

    elif name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None)
        if in_channels != 3:
            model.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)

    elif name == "EfficientNetB0":
        model = models.efficientnet_b0(weights=None)
        if in_channels != 3:
            model.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)

    elif name == "InceptionV3":
        model = models.inception_v3(weights=None, aux_logits=False)
        if in_channels != 3:
            model.Conv2d_1a_3x3.conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 1)

    elif name == "AlexNet":
        model = models.alexnet(weights=None)
        if in_channels != 3:
            model.features[0] = nn.Conv2d(in_channels, 64, kernel_size=11, stride=4, padding=2)
        model.classifier[6] = nn.Linear(4096, 1)

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model
