import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import pandas as pd

from FlagEmbedding import FlagModel

data = np.load('preeclampsia_embedding_0130.npz')
model = FlagModel('./training_embedding/models', 
                  query_instruction_for_retrieval="为这个句子生成表示以用于检索相关文章：",
                  use_fp16=True) # Setting use_fp16 to True speeds up computation with a slight performance degradation
# 诊断结果
diagnostic_results = data['diagnostic_results'].tolist()


all_embedings = []
for i in range(0, len(diagnostic_results), 512):
    print(i,i+512)
    result = model.encode(diagnostic_results[i:i+512])
    all_embedings.append(result)

train_data = pd.read_excel("train_embedding.xlsx")
test_data = pd.read_excel("test_embedding.xlsx")

train_index = train_data["Original_Index"].values
test_index = test_data["Original_Index"].values

new_train_data = all_embedings[train_index]
new_test_data = all_embedings[test_index]

new_train_df = pd.DataFrame(new_train_data)
new_test_df = pd.DataFrame(new_test_data)


new_train_df["Target"] = train_data["Target"]
new_train_df["Original_Index"] = train_data["Original_Index"]
new_test_df["Target"] = test_data["Target"]
new_test_df["Original_Index"] = test_data["Original_Index"]


new_train_df.to_excel('train_embedding_bge_final.xlsx', index=False, engine='openpyxl')
new_test_df.to_excel('test_embedding_bge_final.xlsx', index=False, engine='openpyxl')
