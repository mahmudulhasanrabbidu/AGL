# # main.py
# import torch
# import torch.optim as optim
# from collections import defaultdict
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# import time
# from models import get_model
# from utils import prepare_loaders

# # device
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Loss functions
# bce_loss = torch.nn.BCEWithLogitsLoss()

# def my_sigmoid_r(y_pred, y_true, eps=1e-7):
#     y_prob = torch.sigmoid(y_pred)
#     loss = -(y_true * torch.log(y_prob + eps) + (1 - y_true) * torch.log(1 - y_prob + eps))
#     return loss.mean()

# loss_functions = [
#     ("BCE", bce_loss),
#     ("MySigmoidR", my_sigmoid_r)
# ]

# # Training function
# def train_with_multiple_loss_functions(loss_functions, model_name, train_loader, val_loader, epochs=500):
#     in_channels = 3 if model_name=="InceptionV3" else 1

#     time_results = {}
#     loss_histories = {}
#     metric_histories = {}

#     for loss_name, loss_fn in loss_functions:
#         model = get_model(model_name, in_channels=in_channels).to(device)
#         optimizer = optim.Adam(model.parameters(), lr=0.001)

#         loss_histories[loss_name] = []
#         metric_histories[loss_name] = defaultdict(list)

#         start_time = time.time()
#         model.train()

#         for epoch in range(epochs):
#             epoch_loss = 0
#             for data, targets in train_loader:
#                 data, targets = data.to(device), targets.to(device)
#                 outputs = model(data)
#                 loss = loss_fn(outputs, targets)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 epoch_loss += loss.item()

#             loss_histories[loss_name].append(epoch_loss / len(train_loader))

#             # Validation
#             model.eval()
#             all_preds, all_labels = [], []
#             with torch.no_grad():
#                 for val_data, val_targets in val_loader:
#                     val_data, val_targets = val_data.to(device), val_targets.to(device)
#                     val_outputs = model(val_data)
#                     val_outputs = torch.sigmoid(val_outputs)
#                     all_preds.extend(val_outputs.cpu().numpy())
#                     all_labels.extend(val_targets.cpu().numpy())

#             bin_preds = [1 if p > 0.5 else 0 for p in all_preds]
#             acc = accuracy_score(all_labels, bin_preds)
#             prec = precision_score(all_labels, bin_preds, zero_division=0)
#             rec = recall_score(all_labels, bin_preds, zero_division=0)
#             f1 = f1_score(all_labels, bin_preds, zero_division=0)
#             try:
#                 auc = roc_auc_score(all_labels, all_preds)
#             except:
#                 auc = float('nan')

#             metric_histories[loss_name]['accuracy'].append(acc)
#             metric_histories[loss_name]['precision'].append(prec)
#             metric_histories[loss_name]['recall'].append(rec)
#             metric_histories[loss_name]['f1'].append(f1)
#             metric_histories[loss_name]['auc'].append(auc)

#             model.train()

#         time_results[loss_name] = time.time() - start_time
#         print(f"[{loss_name}] {model_name} finished in {time_results[loss_name]:.2f}s")

#     return time_results, loss_histories, metric_histories





# main.py
import torch
import torch.optim as optim
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import time
import os
import numpy as np
from models import get_model
from utils import prepare_loaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Loss functions
bce_loss = torch.nn.BCEWithLogitsLoss()

def my_sigmoid_r(y_pred, y_true, eps=1e-7):
    y_prob = torch.sigmoid(y_pred)
    loss = -(y_true * torch.log(y_prob + eps) + (1 - y_true) * torch.log(1 - y_prob + eps))
    return loss.mean()

loss_functions = [
    ("BCE", bce_loss),
    ("MySigmoidR", my_sigmoid_r)
]

# Directory to save results
SAVE_DIR = "training_results_uci"
os.makedirs(SAVE_DIR, exist_ok=True)

# Training function
def train_with_multiple_loss_functions(loss_functions, model_name, train_loader, val_loader, epochs=50):
    in_channels = 3 if model_name=="InceptionV3" else 1

    time_results = {}
    loss_histories = {}
    metric_histories = {}

    for loss_name, loss_fn in loss_functions:
        model = get_model(model_name, in_channels=in_channels).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        loss_histories[loss_name] = []
        metric_histories[loss_name] = defaultdict(list)

        start_time = time.time()
        model.train()

        for epoch in range(epochs):
            epoch_loss = 0
            for data, targets in train_loader:
                data, targets = data.to(device), targets.to(device)
                outputs = model(data)
                loss = loss_fn(outputs, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            loss_histories[loss_name].append(epoch_loss / len(train_loader))

            # Validation
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for val_data, val_targets in val_loader:
                    val_data, val_targets = val_data.to(device), val_targets.to(device)
                    val_outputs = model(val_data)
                    val_outputs = torch.sigmoid(val_outputs)
                    all_preds.extend(val_outputs.cpu().numpy())
                    all_labels.extend(val_targets.cpu().numpy())

            bin_preds = [1 if p > 0.5 else 0 for p in all_preds]
            acc = accuracy_score(all_labels, bin_preds)
            prec = precision_score(all_labels, bin_preds, zero_division=0)
            rec = recall_score(all_labels, bin_preds, zero_division=0)
            f1 = f1_score(all_labels, bin_preds, zero_division=0)
            try:
                auc = roc_auc_score(all_labels, all_preds)
            except:
                auc = float('nan')

            metric_histories[loss_name]['accuracy'].append(acc)
            metric_histories[loss_name]['precision'].append(prec)
            metric_histories[loss_name]['recall'].append(rec)
            metric_histories[loss_name]['f1'].append(f1)
            metric_histories[loss_name]['auc'].append(auc)

            model.train()

        time_results[loss_name] = time.time() - start_time
        print(f"[{loss_name}] {model_name} finished in {time_results[loss_name]:.2f}s")

        # -------------------- Save results --------------------
        np.save(os.path.join(SAVE_DIR, f"time_{loss_name}_{model_name}.npy"), time_results[loss_name])
        np.save(os.path.join(SAVE_DIR, f"loss_{loss_name}_{model_name}.npy"), np.array(loss_histories[loss_name]))
        for metric, values in metric_histories[loss_name].items():
            np.save(os.path.join(SAVE_DIR, f"{metric}_{loss_name}_{model_name}.npy"), np.array(values))

    return time_results, loss_histories, metric_histories
