# models.py
import torch.nn as nn
import torchvision.models as models

def get_model(name):
    if name == "ResNet18":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "ResNet50":
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "VGG16":
        model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(4096, 1)
    elif name == "DenseNet121":
        model = models.densenet121(pretrained=False)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif name == "MobileNetV2":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif name == "EfficientNetB0":
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif name == "InceptionV3":
        model = models.inception_v3(pretrained=False, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "AlexNet":
        model = models.alexnet(pretrained=False)
        model.classifier[6] = nn.Linear(4096, 1)
    else:
        raise ValueError(f"Unknown model name: {name}")
    
    return model
