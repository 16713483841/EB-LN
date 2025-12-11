### embedding模型

微调`bge-large-zh-1.5`，参考：https://github.com/FlagOpen/FlagEmbedding/tree/master/examples/finetune

数据集：https://www.modelscope.cn/models/iic/nlp_corom_sentence-embedding_chinese-base-medical/summary

训练数据保存在 `train_embedding/data`

训练命令保存在 `train_embedding/run_train.txt`

训练的模型保存在 `train_embedding/models`

### 全神经网络

网格搜索seed的方式找到一个和ada较为平齐的模型，保存在`saved_model`

该模型测试结果为：

```
[[234 187]
 [  5  26]]
Accuracy: 0.5752212389380531
Recall: 0.8387096774193549
Precision: 0.12206572769953052
F1 score: 0.21311475409836064
```

制作训练和测试数据embedding：`run_bge_embedding.py`

网格搜索代码:`grid_sample_trainning.py`