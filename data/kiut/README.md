# KiUT 预计算特征

本目录保存 Seg4RRG 数据加载器直接使用的三个 HDF5 文件。节点顺序和 18 × 512 的症状嵌入一致。

| 文件 | 来源 | 键与形状 |
| --- | --- | --- |
| symptom_f.h5 | KiUT_Code/symptom_f.h5 | feature_embedding，18 × 512 |
| symptom_pro.h5 | KiUT_Code/symptom_pro.h5 | 276,778 个 MIMIC-CXR 图像文件名，每项 1 × 18 |
| iu_symptom_pro.h5 | IJCAI2024/iu_symptom_pro.h5，KiUT 的 IU-Xray loader 引用的同名配套文件 | 2,955 个 IU-Xray study ID，每项 1 × 18 |

从项目根目录运行时，加载器自动按数据集选择文件。离线概率与具体病例绑定，新图像需要另行生成相同类别顺序的概率。普通 Git 提交忽略 HDF5。在另一份 checkout 中，可运行以下命令从已有特征目录复制并校验这三个文件。在其他位置保存特征时，可通过 --probabilities 和 --embeddings 显式指定路径。

```shell
python tools/import_kiut_features.py --kiut-dir /path/to/KiUT_Code --iu-file /path/to/iu_symptom_pro.h5
```
