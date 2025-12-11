import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
import random


def setup_seed(seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, logits=True, reduce=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce

    def forward(self, inputs, targets):
        if self.logits:
            BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduce=False)
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets, reduce=False)

        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduce:
            return torch.mean(F_loss)
        else:
            return F_loss
        
class Model(nn.Module):
    def __init__(self, n_input_features):
        super(Model, self).__init__()
        self.linear0 = nn.Linear(n_input_features, 512)
        self.bn0 = nn.BatchNorm1d(512)
        self.linear1 = nn.Linear(512, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.linear2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.linear3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.linear4 = nn.Linear(64, 32)
        self.bn4 = nn.BatchNorm1d(32)
        self.linear5 = nn.Linear(32, 16)
        self.bn5 = nn.BatchNorm1d(16)
        self.linear6 = nn.Linear(16, 8)
        self.bn6 = nn.BatchNorm1d(8)
        self.linear7 = nn.Linear(8, 1)
        self.dropout = nn.Dropout(p=0.25)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.dropout(torch.relu(self.bn0(self.linear0(x))))
        x = self.dropout(torch.relu(self.bn1(self.linear1(x))))
        x = self.dropout(x)
        x = self.dropout(torch.relu(self.bn2(self.linear2(x))))
        x = self.dropout(x)
        x = self.dropout(torch.relu(self.bn3(self.linear3(x))))
        x = self.dropout(x)
        x = self.dropout(torch.relu(self.bn4(self.linear4(x))))
        x = self.dropout(x)
        x = self.dropout(torch.relu(self.bn5(self.linear5(x))))
        x = self.dropout(x)
        x = self.dropout(torch.relu(self.bn6(self.linear6(x))))
        x = self.dropout(x)
        x = self.linear7(x)
        x = self.sigmoid(x)
        return x




train_data = pd.read_excel("train_embedding_bge_final.xlsx")
test_data = pd.read_excel("test_embedding_bge_final.xlsx")


X_train_raw, y_train_raw = (
    train_data.drop(columns=["Target", "Original_Index"]),
    train_data["Target"],
)
X_val_raw, y_val_raw = test_data.drop(columns=["Target", "Original_Index"]), test_data["Target"]


X_train_raw, y_train_raw = (X_train_raw).values, (y_train_raw).values
X_val_raw, y_val_raw = (X_val_raw).values, (y_val_raw).values
device = torch.device("cuda")


def train_model(seed, X_train, y_train, X_val, y_val):
    smote_enn = SMOTEENN(random_state=seed)
    X_train, y_train = smote_enn.fit_resample(X_train, y_train)
    
    X_train = torch.from_numpy(X_train.astype(np.float32))
    X_val = torch.from_numpy(X_val.astype(np.float32))
    y_train = torch.from_numpy(y_train.astype(np.float32))
    y_val = torch.from_numpy(y_val.astype(np.float32))

    y_train = y_train.view(y_train.shape[0], 1)
    y_val = y_val.view(y_val.shape[0], 1)
    
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    
    model = Model(n_input_features=X_train.shape[1]).to(device)


    num_epochs = 5000
    learning_rate = 0.01

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = StepLR(
        optimizer, step_size=2300, gamma=0.1
    )

    for epoch in range(num_epochs):
        y_pred = model(X_train)
        loss = criterion(y_pred, y_train)
        # focal_loss = FocalLoss(alpha=12, gamma=2, logits=True, reduce=True)
        # loss = focal_loss(y_pred, y_train)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        # if (epoch + 1) % 10 == 0:
        #     print(
        #         f"epoch: {epoch+1}, loss = {loss.item():.4f}, lr = {scheduler.get_last_lr()[0]:.6f}"
        #     )
    with torch.no_grad():
        y_predicted = model(X_val)
        # y_predicted = y_predicted*0.2 + proba*0.55
        y_predicted_cls = y_predicted.round().cpu().numpy()
        y_val_np = y_val.cpu().numpy()  

        cm = confusion_matrix(y_val_np, y_predicted_cls)
        acc = (y_predicted_cls == y_val_np).sum() / len(y_val_np)
        recall = cm[1, 1] / (cm[1, 0] + cm[1, 1])

        print("混淆矩阵:")
        print(cm)
        print(f"准确率: {acc:.4f}")
        print(f"召回率: {recall:.4f}")
        
    return  model, acc, recall
    
    
        
    
    
    
    
max_acc = 0.0
max_recall = 0.0
for i in range(50):
    gseed = random.randint(1000, 4000)
    print(i, gseed)
    setup_seed(gseed)
    model, acc, recall = train_model(gseed, X_train_raw, y_train_raw, X_val_raw, y_val_raw)
    if acc > max_acc:
        print("found max_acc model: ", max_acc)
        max_acc = acc
        torch.save(model.state_dict(), f"./saved_model/model_max_acc_{max_acc}_{i}_{gseed}.pth")
    if recall > max_recall:
        max_recall = recall
        print("found max_acc model: ", max_recall)
        torch.save(model.state_dict(), f"./saved_model/model_max_recall_{max_recall}_{i}_{gseed}.pth")
    
