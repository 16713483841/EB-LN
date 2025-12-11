import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, mean_squared_error, confusion_matrix)
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

seed = 42
np.random.seed(seed)

train = pd.read_excel('D:/python/py document/corr_train.xlsx')
test = pd.read_excel('D:/python/py document/corr_test.xlsx')


y_train = train['是否PE(PE为1，未发病为0）'].values
X_train = train.drop(columns=['是否PE(PE为1，未发病为0）'])
y_test  = test['是否PE(PE为1，未发病为0）'].values
X_test  = test.drop(columns=['是否PE(PE为1，未发病为0）'])

feat_names = X_train.columns.to_list()

def rank_mutual_info(X, y):
    scores = mutual_info_classif(X, y, random_state=seed)
    return np.argsort(scores)[::-1], scores

def rank_rf_importance(X, y):
    rf = RandomForestClassifier(n_estimators=500, random_state=seed, class_weight='balanced')
    rf.fit(X, y)
    scores = rf.feature_importances_
    return np.argsort(scores)[::-1], scores

def rank_abs_pearson(X, y):
    scores = []
    for i in range(X.shape[1]):
        try:
            r, _ = pearsonr(X.iloc[:, i].values, y)
            scores.append(abs(r))
        except Exception:
            scores.append(0.0)
    return np.argsort(scores)[::-1], np.array(scores)

rankers = {
    "MI": rank_mutual_info(X_train, y_train),
    "RF": rank_rf_importance(X_train, y_train),
    "PCorr": rank_abs_pearson(X_train, y_train)
}

top_ks = [5, 10, 15] if X_train.shape[1] > 15 else [max(3, X_train.shape[1]//3), max(5, X_train.shape[1]//2), X_train.shape[1]-1]
candidates = []

candidates.append(("Baseline_all_features", np.arange(X_train.shape[1])))

for tag, (order, _) in rankers.items():
    for k in top_ks:
        k = min(k, X_train.shape[1])
        idx = order[:k]
        candidates.append((f"{tag}_Top{k}", idx))


def cv_score_auc(X, y, idx):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    aucs = []
    for tr, va in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=500, max_depth=None, min_samples_split=2, 
                                    random_state=seed, class_weight='balanced')
        rf.fit(X.iloc[tr, idx], y[tr])
        proba = rf.predict_proba(X.iloc[va, idx])[:,1]
        aucs.append(roc_auc_score(y[va], proba))
    return float(np.mean(aucs))

X_train_np = X_train.reset_index(drop=True)  

cv_results = []
for name, idx in candidates:
    auc_cv = cv_score_auc(X_train_np, y_train, idx)
    cv_results.append((name, idx, auc_cv))

cv_results.sort(key=lambda x: x[2], reverse=True)
best_name, best_idx, best_cv_auc = cv_results[0]

print(f"[CV] 最优子集: {best_name}, 10 折 AUROC={best_cv_auc:.4f}")


def evaluate_subset(name, idx):
    rf = RandomForestClassifier(n_estimators=500, random_state=seed, class_weight='balanced')
    rf.fit(X_train_np.iloc[:, idx], y_train)

    y_proba = rf.predict_proba(X_test.iloc[:, idx])[:,1]


    threshold = 0.15
    y_pred = (y_proba >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    auroc = roc_auc_score(y_test, y_proba)
    aupr  = average_precision_score(y_test, y_proba)
    

    try:
        from sklearn.metrics import root_mean_squared_error
        rmse = root_mean_squared_error(y_test, y_proba)
    except ImportError:

        mse = mean_squared_error(y_test, y_proba)
        rmse = np.sqrt(mse)
    
    cm    = confusion_matrix(y_test, y_pred)

    print(f"\n[Test] {name}: ACC={acc:.3f}  P={pre:.3f}  R={rec:.3f}  F1={f1:.3f}  AUROC={auroc:.3f}  AUPR={aupr:.3f}  RMSE={rmse:.3f}")
    print("Confusion Matrix:\n", cm)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(); plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={auroc:.3f})')
    plt.plot([0,1],[0,1],'--'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title('ROC'); plt.legend(); plt.show()

    if name == best_name:
     np.save('D:/python/py document/save_x3.npy', fpr)
     np.save('D:/python/py document/save_y3.npy', tpr)
     print("最优模型的 ROC 曲线结果已保存")

evaluate_subset(best_name, best_idx)