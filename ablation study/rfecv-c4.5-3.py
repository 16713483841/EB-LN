import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve
from sklearn.feature_selection import RFECV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score,confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
seed = 42
np.random.seed(seed)

try:
      train_data = pd.read_excel('D:/python/py document/corr_train.xlsx')
      test_data = pd.read_excel('D:/python/py document/corr_test.xlsx')
except FileNotFoundError:
    print("File not found. Please check the file paths.")
    exit()


X_train = train_data.drop(columns=['是否PE(PE为1，未发病为0）'])
y_train = train_data['是否PE(PE为1，未发病为0）']

X_test = test_data.drop(columns=['是否PE(PE为1，未发病为0）'])
y_test = test_data['是否PE(PE为1，未发病为0）']


scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


clf = DecisionTreeClassifier(
  criterion='entropy',
    max_depth=5,             
    min_samples_split=5,     
    min_samples_leaf=3,     
    random_state=seed
)


rfecv = RFECV(
    estimator=clf, 
    cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=seed),
    scoring='recall',             
    min_features_to_select=3,     
    step=1,                        
    n_jobs=-1                     
)



rfecv.fit(X_train_scaled, y_train)


print("Feature ranking:", rfecv.ranking_)


X_train_selected = rfecv.transform(X_train_scaled)
X_test_selected = rfecv.transform(X_test_scaled)


clf.fit(X_train_selected, y_train)


y_score = clf.predict_proba(X_test_selected)[:, 1]


manual_threshold =0.15


y_pred = (y_score >= manual_threshold).astype(int)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

recall = recall_score(y_test, y_pred)
print("Recall:", recall)


f1 = f1_score(y_test, y_pred)
print("F1-score:", f1)


y_score = clf.predict_proba(X_test_selected)[:, 1]
fpr4, tpr4, thresholds = roc_curve(y_test, y_score)
roc_auc = auc(fpr4, tpr4)
np.save('D:/python/py document/save_x4',fpr4)
np.save('D:/python/py document/save_y4',tpr4)

plt.figure()
lw = 2
plt.plot(fpr4, tpr4, color='darkorange', lw=lw, label='ROC curve (area = %0.3f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curve')
plt.legend(loc="lower right")
plt.show()

cm = confusion_matrix(y_test, y_pred)
print("\n=== 混淆矩阵 ===")
print(cm)