# CLIP Multilabel Classification

基于 COMP5329 A2 团队项目的图文多标签分类。使用冻结 CLIP ViT-B/32 提取图像与文本特征，将两路 512 维特征拼接为 1024 维输入，比较 MLP、Dropout MLP 与一维 CNN 分类头。

## Pipeline

```mermaid
flowchart LR
 Image --> CLIP[Pretrained frozen CLIP]
 Text --> CLIP
 CLIP --> Features[512 image and 512 text features]
 Features --> Head[MLP or CNN]
 Head --> Probability[18 sigmoid probabilities]
 Probability --> Metrics[Macro F1 and micro F1]
```

CLIP 不在此项目中从零训练或微调。18 个标签分别用 sigmoid 输出，分类头使用 BCE。原课程 Notebook 的预处理、训练和预测保存在 `notebooks/`；新的便携入口位于仓库根目录。

## Run without dataset

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --synthetic --epochs 2
```

合成标签由输入的部分维度生成，仅验证数据、训练、指标和 checkpoint 链路，不代表真实多模态任务效果。

## Real feature workflow

```bash
python -m pip install -r requirements-encoder.txt
python extract_features.py --csv data/samples.csv --image-root data/images --output data/features.npz
python train.py --features data/features.npz --model dropout-mlp --metric macro_f1 --epochs 30
python predict.py --features data/test_features.npz --checkpoint outputs/best.pt --output outputs/predictions.npz
```

CSV 列为 `image,text,labels`，labels 使用空格分隔的 0–17 类 ID。CLIP 编码器只在显式执行特征提取时加载权重，可能需要网络下载。NPZ 保存 `image_features[N,512]`、`text_features[N,512]`、`labels[N,18]`。推理允许不带 labels。

新训练入口按固定种子进行 80/20 划分，并同时报告 macro/micro F1，选择指标由参数指定。阈值固定为 0.5，空分母按零处理。真实数据存在同源图像或重复文本时，应在划分前按源分组，避免泄漏；当前 CLI 使用随机样本划分，没有声称完成分组评估。

## 本次修复和指标口径

- 明确 macro 与 micro 两种 F1，加入不平衡标签案例测试，避免只写含义不清的 F1。
- 最佳 checkpoint 使用参数深拷贝，避免后续训练更新同一参数存储。
- 原 Notebook 的 metric 对象可能跨 epoch 累积状态；便携版每次从完整验证数组独立计算指标。
- 原 README 的 0.8637、0.8610、0.8414 为历史记录，原代码未显式设平均方式；本仓库不将这些数值标成修复版 macro F1，也不声称重新复现了这些成绩。

## Verification and contribution

4 项测试通过：宏/微 F1 区分、零分母、非法输入、三类分类头的形状和有限梯度。合成训练和 checkpoint 保存检查通过。预训练 CLIP 编码、真实课程数据和旧模型权重未在本次重跑。详见 [release checks](results/release_checks.json)。

原团队：Haotian Chu、Jingliang Wei、Wanxin Bao。此处展示完整团队方法，具体个人模块分工未推定。发布模块化、指标修正和测试使用 Codex 辅助。见 [PROVENANCE](PROVENANCE.md)。
