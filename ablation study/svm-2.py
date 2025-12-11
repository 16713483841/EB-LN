import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
SEED = 42
np.random.seed(SEED)

TRAIN_FILE = r'D:/python/py document/corr_train.xlsx'
TEST_FILE  = r'D:/python/py document/corr_test.xlsx'
TARGET_COL = '是否PE(PE为1，未发病为0）'
SAVE_FPR = 'save_fpr.npy'
SAVE_TPR = 'save_tpr.npy'


def ensure_binary01_strict(y, pos_label=1):
    """严格用于 y_true：必须确为二分类。"""
    y = np.asarray(y)
    uniq = np.unique(y)
    if len(uniq) != 2:
        raise ValueError(f"Expected binary labels, got {uniq}")
    if set(uniq.tolist()) == {0, 1}:
        return y.astype(int)
    if set(uniq.tolist()) == {-1, 1}:
        return (y == 1).astype(int)
    pos = pos_label if pos_label in uniq else uniq[1]
    return (y == pos).astype(int)

def to01_allow_single(y, pos_label=1):
    """用于 y_pred 或子集标签：允许只有一个唯一值。
       规则：等于 pos_label -> 1，其余 -> 0。
    """
    y = np.asarray(y)
    uniq = np.unique(y)
    if len(uniq) == 2:
        if set(uniq.tolist()) == {0, 1}:
            return y.astype(int)
        if set(uniq.tolist()) == {-1, 1}:
            return (y == 1).astype(int)
        pos = pos_label if pos_label in uniq else uniq[1]
        return (y == pos).astype(int)
    return (y == pos_label).astype(int)

def calculate_g_mean(y_true, y_pred, pos_label=1):
    """G-mean = sqrt(sensitivity * specificity)，允许 y_pred 单类。"""
    y_true = ensure_binary01_strict(y_true, pos_label)
    y_pred = to01_allow_single(y_pred, pos_label)
    pos = (y_true == 1).sum()
    neg = (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    sens = ((y_true == 1) & (y_pred == 1)).sum() / pos
    spec = ((y_true == 0) & (y_pred == 0)).sum() / neg
    return float(np.sqrt(max(sens, 0.0) * max(spec, 0.0)))


def make_gamma_grid_up_to_1_over_d(d):
    """{2^-20, 2^-19.5, ..., 1/d}；若 1/d ≤ 2^-20，则仅取上界 1/d。"""
    upper = 1.0 / float(d)
    start = 2.0 ** -20
    if upper <= start:
        return [upper]
    grid, g = [], start
    step = 2.0 ** 0.5 
    while g <= upper:
        grid.append(g)
        g *= step
    if grid[-1] < upper * 0.999: 
        grid.append(upper)
    return grid

def min_max_gamma_selection(X_train, y_train, gamma_values, C, pos_label=1):
    """在训练集上按 G-mean 打分，选取得到最大 G-mean 的最小 γ。"""
    best_g, best_gammas = -np.inf, []
    y_arr = np.asarray(y_train)
    for gamma in gamma_values:
        clf = SVC(kernel='rbf', gamma=gamma, C=C)
        clf.fit(X_train, y_arr)
        pred = clf.predict(X_train)
        g = calculate_g_mean(y_arr, pred, pos_label=pos_label)
        if g > best_g:
            best_g, best_gammas = g, [gamma]
        elif np.isclose(g, best_g, atol=1e-12, rtol=0.0):
            best_gammas.append(gamma)
    return float(min(best_gammas)), float(best_g)


def b_svm_predict(clf: SVC, X, y_train, C, pos_label=1):
    """
    Δ = ( #PUSV − #NUSV ) / #USV，判别用 f(x) > Δ
    非界 SV：0 < alpha < C（含数值容差）
    """
    sv_idx = clf.support_
    y_sv = np.asarray(y_train)[sv_idx]
    alpha_y = clf.dual_coef_.ravel()
    alpha = np.abs(alpha_y)
    tol = 1e-6
    unbounded_mask = (alpha > tol) & (alpha < C - tol)
    if not np.any(unbounded_mask):
        return (clf.decision_function(X) > 0.0).astype(int)
    y_unb01 = to01_allow_single(y_sv[unbounded_mask], pos_label=pos_label)
    PUSV = int((y_unb01 == 1).sum())
    NUSV = int((y_unb01 == 0).sum())
    USV = PUSV + NUSV
    if USV == 0:
        return (clf.decision_function(X) > 0.0).astype(int)
    delta = (PUSV - NUSV) / float(USV)
    f = clf.decision_function(X)
    return (f > delta).astype(int)


if not os.path.exists(TRAIN_FILE) or not os.path.exists(TEST_FILE):
    raise FileNotFoundError(f"Check paths:\n  TRAIN_FILE={TRAIN_FILE}\n  TEST_FILE={TEST_FILE}")

train_df = pd.read_excel(TRAIN_FILE)
test_df  = pd.read_excel(TEST_FILE)
if TARGET_COL not in train_df or TARGET_COL not in test_df:
    raise KeyError(f"Column '{TARGET_COL}' not found.")

X_train_df = train_df.drop(columns=[TARGET_COL]).select_dtypes(include=[np.number])
X_test_df  = test_df.drop(columns=[TARGET_COL]).select_dtypes(include=[np.number])
y_train = ensure_binary01_strict(train_df[TARGET_COL].values, pos_label=1)
y_test  = ensure_binary01_strict(test_df[TARGET_COL].values,  pos_label=1)

imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_train_df.values))
X_test  = scaler.transform(imputer.transform(X_test_df.values))


d = X_train.shape[1]
C = np.sqrt(d)  # 或 C=np.sqrt(d)
gamma_values = make_gamma_grid_up_to_1_over_d(d)
opt_gamma, train_g = min_max_gamma_selection(X_train, y_train, gamma_values, C=C, pos_label=1)
print(f"Optimal gamma: {opt_gamma:.12g} | Train G-mean: {train_g:.6f}")


svm = SVC(kernel='rbf', gamma=opt_gamma, C=C)
svm.fit(X_train, y_train)
y_pred_bsvm = b_svm_predict(svm, X_test, y_train, C=C)  # b-SVM 阈值 Δ



acc = accuracy_score(y_test, y_pred_bsvm)
recall = recall_score(y_test, y_pred_bsvm, pos_label=1)
f1 = f1_score(y_test, y_pred_bsvm, pos_label=1)
cm = confusion_matrix(y_test, y_pred_bsvm)

print("\n=== Classification Metrics (b-SVM) ===")
print(f"Accuracy : {acc:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print("Confusion matrix:")
print(cm)

y_score = svm.decision_function(X_test)
fpr, tpr, _ = roc_curve(y_test, y_score, pos_label=1)
roc_auc = auc(fpr, tpr)
np.save('D:/python/py document/save_x2', fpr); np.save('D:/python/py document/save_y2', tpr)

plt.figure()
plt.plot(fpr, tpr, lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], lw=2, linestyle='--')
plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('RBF-SVM ROC'); plt.legend(loc="lower right")
plt.show()
