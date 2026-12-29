import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import math

# Define pseudo-image size for each model
MODEL_IMAGE_SIZE = {
    "ResNet18": (32, 32),
    "ResNet50": (32, 32),
    "VGG16": (32, 32),
    "DenseNet121": (32, 32),
    "MobileNetV2": (32, 32),
    "EfficientNetB0": (32, 32),
    "InceptionV3": (75, 75),
    "AlexNet": (32, 32)
}

class BreastCancerDataset(Dataset):
    def __init__(self, X, y, img_size=(32,32), channels=3):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.img_size = img_size
        self.channels = channels

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        h, w = self.img_size
        target_size = h * w

        # Pad or truncate features
        n_features = x.shape[0]
        if n_features < target_size:
            pad = torch.zeros(target_size - n_features)
            x = torch.cat([x, pad])
        else:
            x = x[:target_size]

        x = x.view(1, h, w)
        if self.channels == 3:
            x = x.repeat(3, 1, 1)

        return x, self.y[idx]

def prepare_loaders(batch_size=64, test_size=0.2, random_state=42, model_name="ResNet18"):
    data = load_breast_cancer()
    X, y = data.data, data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    img_size = MODEL_IMAGE_SIZE.get(model_name, (32,32))
    channels = 3

    train_dataset = BreastCancerDataset(X_train, y_train, img_size=img_size, channels=channels)
    val_dataset = BreastCancerDataset(X_val, y_val, img_size=img_size, channels=channels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
