# utils.py
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class BreastCancerDataset(Dataset):
    def __init__(self, X, y, img_shape=(1,6,5), model_name="default"):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.img_shape = img_shape
        self.model_name = model_name

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].view(self.img_shape)
        # InceptionV3 needs 3 channels
        if self.model_name == "InceptionV3":
            x = x.repeat(3,1,1)
        return x, self.y[idx]

def prepare_loaders(batch_size=64, test_size=0.2, model_name="default"):
    data = load_breast_cancer()
    X, y = data.data, data.target
    X = StandardScaler().fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    train_dataset = BreastCancerDataset(X_train, y_train, model_name=model_name)
    val_dataset = BreastCancerDataset(X_val, y_val, model_name=model_name)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
