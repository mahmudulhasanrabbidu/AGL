import torch

def my_sigmoid_r(y_pred, y_true, eps=1e-7):
    """
    Custom loss for binary classification.
    """
    return (-1) * torch.log((1 - y_true - y_pred + eps)).mean()
