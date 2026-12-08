# Seg4RRG

Seg4RRG 从胸部 X 光片生成放射学报告。图像编码器将解剖分割得到的局部特征与全局视觉特征融合，先验知识编码器根据影像的症状概率建立图表示。报告解码器在生成文本时利用这两类信息。

[![Seg4RRG 模型架构：胸片编码、症状图编码与报告解码](docs/figures/seg4rrg_model_v2.png)](docs/figures/seg4rrg_model_v2.pdf)

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `data/` | IU-Xray、MIMIC-CXR 的数据路径和 `kiut/` 离线症状特征 |
| `models/models.py` | 组装 `Seg4RRG`，执行单视图和双视图的前向计算 |
| `modules/visual_extractor.py` | 解剖 Segmentor 和共享视觉编码器 |
| `modules/base_cmn.py`、`modules/report_decoder.py` | 跨模态记忆、视觉解码和报告生成 |
| `modules/prior_knowledge.py` | 症状图编码、对齐和知识提炼注意力 |
| `modules/datasets.py`、`modules/dataloaders.py` | 读取胸片、参考报告、掩膜和症状特征，按 study 组批 |
| `modules/loss.py`、`modules/trainer.py` | 报告损失、动态像素不平衡损失、训练与验证 |
| `modules/tester.py`、`modules/metrics.py`、`pycocoevalcap/` | 生成报告、可视化、分割和报告评价 |

## 输入数据

默认从 `data/iu_xray/` 或 `data/mimic_cxr/` 读取 `annotation.json`、`images/`。标注文件的顶层键为 `train`、`val` 和 `test`。记录包含 `id`、`image_path` 和 `report`。可通过 `--ann_path`、`--image_dir`、`--mask_dir` 指定本地数据位置。

- **IU-Xray**：每个病例按正位、侧位顺序提供两张片。正位进入 Segmentor，局部特征与原图拼接后经 1×1 投影和共享编码器，并与全局特征相加。侧位直接经过共享编码器。两个视图的空间特征共同参与报告生成。
- **MIMIC-CXR**：取记录的第一张片，经过 Segmentor 和视觉融合。训练和评估 mDice 时，参考掩膜需与所选影像对应，包括数据集中的侧位片。
- **参考掩膜**：训练和验证均使用四个通道，依次为骨、肺、心脏和纵隔。IU-Xray 支持 `<mask_dir>/<study_id>.npy` 或原实验的 `<study_id>/0_mask/{bone,lung,heart,mediastinum}_concat.pkl`。MIMIC-CXR 默认使用 `<mask_dir>/<图像文件名去扩展名>.npy`，也可用记录中的 `mask_key` 显式配对。
- **症状特征**：默认从 `data/kiut/` 读取每例的 18 维概率和共享的 18 × 512 嵌入。也支持 `--probabilities`、`--embeddings`。测试新影像时需要配套概率。[KiUT 特征说明](data/kiut/README.md)

## 训练

Python 依赖见 `requirement.txt`。METEOR 使用 `pycocoevalcap/meteor/` 的 Java 评分器，需将 Java 加入 PATH。

```shell
python main_train.py --dataset_name iu_xray --ann_path data/iu_xray/annotation.json --image_dir data/iu_xray/images --mask_dir data/iu_xray/masks --save_dir results/iu_xray --epochs 60
python main_train.py --dataset_name mimic_cxr --ann_path data/mimic_cxr/annotation.json --image_dir data/mimic_cxr/images --mask_dir data/mimic_cxr/masks --save_dir results/mimic_cxr --epochs 30
```

也可运行 `bash train_iu_xray.sh` 或 `bash train_mimic_cxr.sh`。脚本接受额外的参数，例如 `--device cuda --batch_size 8`。验证集联合损失最低的权重保存在 `<save_dir>/model_best.pth`。默认 Segmentor 使用 ResNet-50，视觉编码器使用 ResNet-101。通过 `--visual_weights` 加载本地 torchvision 视觉权重，省略时随机初始化。`--small` 用于小规模调试。

两个数据集均采用 `0.6 × 报告损失 + 0.4 × 分割损失`，分割损失为 `0.5 × BCE + 0.5 × L_PI`。L_PI 对四个解剖通道的前景重叠进行平均，平滑常数为 0.1，参考前景为空的通道贡献为零。FN、FP 权重初始均为 0.5，训练步结束后根据两类软错误的占比做指数移动平均；动量默认为 0.9，验证时固定。症状图使用 18 个节点及自环，知识提炼器的查询矩阵随报告损失通过反向传播更新。

## 测试、评估和可视化

```shell
python main_test.py --dataset_name iu_xray --load results/iu_xray/model_best.pth --save_dir results/iu_xray --mask_dir data/iu_xray/masks --segmentation_scores results/iu_xray/dice.json --scores results/iu_xray/scores.json
python main_plot.py --dataset_name mimic_cxr --load results/mimic_cxr/model_best.pth --save_dir results/mimic_cxr --limit 5
```

- `main_test.py` 使用贪心解码，将报告写入 `<save_dir>/test_reports.jsonl`。指定 `--scores` 时同时计算 BLEU-1～4、METEOR 和 ROUGE-L，参考报告使用训练词表解码。指定 `--segmentation_scores` 时计算四类 Dice 及 mDice；预测二值化阈值为 0.5，先按类跨评估集累计像素，再对四类等权平均。整个评估集上预测和参考均为空的类按 1 计，并输出分母。
- `main_plot.py` 将生成词对应的最后一层视觉交叉注意力叠加在输入影像上，写入 `<save_dir>/attentions/`。IU-Xray 的两个视图并排显示。索引文件记录 study ID 和生成文本。
- `compute_ce.py` 可以单独评价已生成的 JSONL。`--export-label-inputs` 导出 CheXbert 输入，两份对应的标注 CSV 通过 `--reference-labels`、`--prediction-labels` 读取。临床指标在 14 类上分别报告 micro 和 macro Precision、Recall、F1，阴性、不确定、未提及均映射为 0。

```shell
python compute_ce.py --reports results/iu_xray/test_reports.jsonl --output results/iu_xray/metrics.json --export-label-inputs results/iu_xray/chexbert
python -m unittest discover -s tests -v
```

项目许可证见 [LICENSE](LICENSE)，报告评分器的许可证见 [pycocoevalcap/license.txt](pycocoevalcap/license.txt)。
