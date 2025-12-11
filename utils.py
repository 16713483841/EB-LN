import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
import xgboost as xgb

import random
import os

seed = 42

def setup_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def reweight(p, class_0_est_instances, others_est_instances):
    new_p = p * np.array(
        [
            [
                1 / (class_0_est_instances if i == 0 else others_est_instances)
                for i in range(p.shape[1])
            ]
        ]
    )
    return new_p / np.sum(new_p, axis=1, keepdims=1)

class Model_E:
    def __init__(self,fold_i):
        
        self.fold_i = fold_i
        
        self.cb_clf=CatBoostClassifier(
            iterations=1000,
            learning_rate=0.01,
            random_state=seed
            )
        self.xgb_clf=xgb.XGBClassifier(
            max_depth = 2,
            n_estimators = 150,
            random_state = seed,
            learning_rate=0.3,
            )

    def fit(self,X_train,y_train, X_val, y_val):   
        self.cb_clf.fit(X_train,y_train,eval_set=(X_val, y_val), verbose=0)   
        self.xgb_clf.fit(X_train,y_train, eval_set=[(X_val,y_val)],verbose=0)

    def predict_proba(self,X):
        pred_val1=self.cb_clf.predict_proba(X)[:,0]
        pred_val2=self.xgb_clf.predict_proba(X)[:,0]

        avg_pred=(pred_val1*0.8+pred_val2*0.2)
        avg_pred=np.array(list(map(lambda x: [x], avg_pred)))
        avg_pred=np.append(avg_pred,1-avg_pred,axis=1)
        inst0=avg_pred[:,0].sum()
        inst1=avg_pred[:,1].sum()

        avg_pred=reweight(avg_pred,inst0,inst1)
        
        return avg_pred
    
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
        
class Model_N(nn.Module):
    def __init__(self, n_input_features):
        super(Model_N, self).__init__()
        self.linear1 = nn.Linear(n_input_features, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.linear2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.linear3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.linear4 = nn.Linear(64, 32)
        self.bn4 = nn.BatchNorm1d(32)
        self.linear5 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(p=0.25)
        self.sigmoid = nn.Sigmoid()
        self.act = nn.LeakyReLU()

    def forward(self, x):
        x = self.act(self.bn1(self.linear1(x)))
        x = self.act(self.bn2(self.linear2(x)))
        # x = self.dropout(self.act(self.bn2(self.linear2(x))))
        x = self.dropout(self.act(self.bn3(self.linear3(x)))) 
        x = self.act(self.bn4(self.linear4(x)))
        x = self.act(self.linear5(x))  
        x = self.sigmoid(x)
        return x