import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import Model_E
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix


train_data = pd.read_excel("ensemble model\dataset\corr_train.xlsx", index_col=None)
test_data = pd.read_excel("ensemble model\dataset\corr_test.xlsx", index_col=None)
# test_data = pd.read_excel("ensemble model\dataset/test.xlsx", index_col=None)

# train_data = pd.read_excel("ensemble model\dataset\ori_train.xlsx", index_col=None)
# test_data = pd.read_excel("ensemble model\dataset\ori_test.xlsx", index_col=None)

train_np_data = train_data.values
test_np_data = test_data.values

y_train = train_np_data[:, 0]
x_train = train_np_data[:, 1:]
y_test = test_np_data[:, 0]
x_test = test_np_data[:, 1:]

model = Model_E(0)
model.fit(x_train, y_train, x_test, y_test)

test_pred_proba = model.predict_proba(x_test)
test_pred_label = np.argmax(test_pred_proba, axis=1)

print('accuracy:', accuracy_score(y_test, test_pred_label))
print('recall:', recall_score(y_test, test_pred_label))
print('precision:', precision_score(y_test, test_pred_label))
print('F1 score:', f1_score(y_test, test_pred_label))
print('confusion matrix:\n', confusion_matrix(y_test, test_pred_label))

test_result_df = pd.DataFrame({
    '真实标签': y_test,
    '预测结果': test_pred_label
})
print(test_result_df.head())

test_result_df.to_excel('ensemble model/result/test_pred_result2.xlsx', index=False)
