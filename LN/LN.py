import pandas as pd
import numpy as np

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
import sys
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import setup_seed, Model_N, FocalLoss

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import confusion_matrix

seed = 42424242
setup_seed(seed)

train_data = pd.read_excel("LN/dataset/b_train.xlsx")
test_data = pd.read_excel("LN/dataset/b_test.xlsx")

X_train, y_train = (
    train_data.drop(columns=["Target", "Original_Index"]),
    train_data["Target"],
)
X_val, y_val = test_data.drop(columns=["Target", "Original_Index"]), test_data["Target"]


X_train, y_train = (X_train).values, (y_train).values
X_val, y_val = (X_val).values, (y_val).values

smote_enn = SMOTEENN(random_state=seed)
smote = SMOTE(
    sampling_strategy="auto",
    random_state=seed,
    k_neighbors=3,
    )
X_train, y_train = smote_enn.fit_resample(X_train, y_train)

X_train = torch.from_numpy(X_train.astype(np.float32))
X_val = torch.from_numpy(X_val.astype(np.float32))
y_train = torch.from_numpy(y_train.astype(np.float32))
y_val = torch.from_numpy(y_val.astype(np.float32))

y_train = y_train.view(y_train.shape[0], 1)
y_val = y_val.view(y_val.shape[0], 1)

device = torch.device("cuda")

X_train = X_train.to(device)
y_train = y_train.to(device)
X_val = X_val.to(device)
y_val = y_val.to(device)

model = Model_N(n_input_features=X_train.shape[1]).to(device)

num_epochs = 2000
learning_rate = 0.1

criterion = FocalLoss(alpha=14.6, gamma=1, logits=False, reduce=True)
optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = StepLR(
    optimizer, step_size=500, gamma=0.5
)

for epoch in range(num_epochs):
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"epoch: {epoch+1}, loss = {loss.item():.4f}, lr = {scheduler.get_last_lr()[0]:.6f}"
        )

with torch.no_grad():
    y_predicted = model(X_val).cpu()
    y_predicted_cls = y_predicted.round().cpu().numpy()
    y_val_np = y_val.cpu().numpy()  

    cm = confusion_matrix(y_val_np, y_predicted_cls)
    acc = (y_predicted_cls == y_val_np).sum() / len(y_val_np)
    recall = cm[1, 1] / (cm[1, 0] + cm[1, 1])

    print("cm:")
    print(cm)
    print(f"acc: {acc:.4f}")
    print(f"rc: {recall:.4f}")
    print(f"f1: {2 * (precision := cm[1, 1] / (cm[0, 1] + cm[1, 1])) * recall / (precision + recall):.4f}")
    print(f"precision: {precision:.4f}")

# predictions_list = []

# for i in range(len(y_val_np)):
#     predictions_list.append(
#         {
#             "数据点": i + 1,
#             "预测结果": y_predicted_cls[i].item(),
#             "真实标签": y_val_np[i],
#         }
#     )

# df_predictions = pd.DataFrame(predictions_list)

# file_path = "LN/result/predictions_f2.xlsx"
# df_predictions.to_excel(file_path, index=False, engine="openpyxl")
# print(df_predictions.shape)

# print(f"预测结果已保存到 {file_path}")
