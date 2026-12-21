# TIDE-L20-30K · 四组 30K 消融重建草案

> **先读 [`STATUS.md`](STATUS.md)：尚不能作为可运行的复现实验代码。** 这是原 `TIDE_L20` 文件丢失后，按已有实验设计重新编写的源代码草稿，不是从原磁盘恢复的版本；没有新的 L20 实测证据。</br>
> 没有发布 Kaggle 小规模训练稿。本文目标是对应 `Baseline`、`Only ILS`、`Only TAN`、`Full TIDE` 四组，每组 **30,000 更新**、单张 NVIDIA L20、14,573 组配对训练数据。

## 原论文与许可

Hongkai Lin, Dingkang Liang, Zhenghao Qi, Xiang Bai. [A Unified Image-Dense Annotation Generation Model for Underwater Scenes](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_A_Unified_Image-Dense_Annotation_Generation_Model_for_Underwater_Scenes_CVPR_2025_paper.html), CVPR 2025，第 961–970 页。[arXiv 2503.21771](https://arxiv.org/abs/2503.21771)。

[官方代码 HongkLin/TIDE](https://github.com/HongkLin/TIDE)。[本项目参考的上游提交](https://github.com/HongkLin/TIDE/commit/d0cba53604b3dd9e16e4f81ce24d7f4be3ba0d4e)，[Apache 2.0 原文](vendor/official/LICENSE)。`vendor/official/` 是未作模型逻辑改写的上游参考模块。实验层 `tide_l20/` 为重建稿，不能充当原作者负责的实现。

## 数据 URL（训练使用范围）

| 来源 | 官方地址 | 数量及角色 |
|---|---|---:|
| TIDE 标注 | https://huggingface.co/datasets/hongk1998/TIDE/tree/main | 按文件名对应 14,573 份深度/掩码/文本；压缩包不含照片 |
| SUIM | https://huggingface.co/datasets/SatwikKambham/suim | `train_val` 1,488 张 + `TEST` 110 张（原文表 1 记作 val），合计 1,598 |
| UIIS | https://huggingface.co/datasets/LiamLian0727/UIIS | train 照片 3,937 张，不用 val |
| USIS10K | https://huggingface.co/datasets/LiamLian0727/USIS10K | train 7,442 张 + test 1,596 张，不用 val |

作者用 Depth Anything 预测深度，用 BLIP-2 生成文本；同类实例合并为语义类别区域。深度是未校准伪标签，不能当作独立的真实测量。底座为 [PixArt-α XL 512](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512) 和 [作者预训练的 Mini-Transformer](https://github.com/HongkLin/TIDE/releases/download/model_weights/TIDE_MiniTransformer.zip)。各数据有独立许可，未将权重或原始数据集打包入仓库。

## 四组设置

| 组 | `--config` | ILS | TAN | 说明 |
|---|---|---|---:|---|
| Baseline | `configs/baseline.json` | 关 | 关 | 另外增加的阴性对照；关闭 TAN 的三条调制，恢复标注 Q/K |
| Only ILS | `configs/ils.json` | 开 | 关 | 两个标注分支复用图像交叉注意力权重 Mᵢ |
| Only TAN | `configs/tan.json` | 关 | 开 | 互相调制并反馈图像，不共享 Mᵢ |
| Full TIDE | `configs/full.json` | 开 | 开 | 联合训练模型 |

四组沿用 512×512、有效 batch 4（微批 4，无梯度累积）、1e-4、500 步 warmup、seed 42；LoRA 32/64/64。冻结 PixArt/Mini 原有权重，训练分支适配器、TAN 等。注意参数数量和模型上下文，独立采样不会保证同一 seed 下四个模型的图片一致。原始论文全模型主训练为 200K；本仓库目标仅为消融 30K。

## 运行入口（待完成）

入口、重建边界与待补表见 [`STATUS.md`](STATUS.md)。

```text
train_30k.py prepare / train / sample / check
tide_l20/core.py    数据处理、随机种子与日志
tide_l20/data.py    索引和来源匹配辅助
tide_l20/model.py   四组开关和模型接口
tide_l20/engine.py  训练循环草稿
tide_l20/infer.py   推理初始化接口草稿
check_results.py    只读日志自检
PIPELINE.md         消息流、复验清单
```

**禁止在无实际日志的情况下报告重现数字。** 先前实验的末段平均总 MSE 曾记录为 Baseline 0.212811、Only ILS 0.208210、Only TAN 0.206466、Full 0.202192；它们来自用户截屏/旧稿转录，日志已丢失，无法从本仓库重新核对。无论历史数字还是新跑数值，都是生成器噪声预测误差，不是论文 Table 4 的真实下游 SILog、A.Rel、δ1、mIoU（后者是分割准确率/深度指标，不是训练 loss）。
