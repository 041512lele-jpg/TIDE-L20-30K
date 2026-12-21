# TIDE-L20-30K · 待验证的 30K 四组重建稿

**这是原代码被删后重写的草案，不是可运行复现版，未在本仓库重新训练。** 没有上传 Kaggle 训练稿。作者原论文与官方代码见下；当前仅作为恢复工程的起点，不应当作已核验结果引用。

## 目标与四组设置

原实验为单张 NVIDIA L20，在 14,573 组配对训练数据上，对 TIDE 做四组各 30,000 次更新：

| 组 | ILS | TAN | 说明 |
|---|---|---:|---|
| Baseline | 关 | 关 | 新增阴性对照，旁路 TAN，恢复独立 Q/K |
| Only ILS | 开 | 关 | 标注分支复用图像交叉注意力 |
| Only TAN | 关 | 开 | 三个方向的特征调制 |
| Full TIDE | 开 | 开 | 完整消融配置 |

本目录有模型适配层、训练与推理重构接口与说明；**当前代码仍未在 GPU 验通**，详细缺口在 [STATUS.md](STATUS.md) 和 [PIPELINE.md](PIPELINE.md)。未发布实测权重、日志或缓存；不从本仓库虚报复现成绩。

## 论文和上游

- [CVPR 2025 论文原文](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_A_Unified_Image_Dense_Annotation_Generation_Model_for_Underwater_Scenes_CVPR_2025_paper.html)（[arXiv](https://arxiv.org/abs/2503.21771)）
- [HongkLin/TIDE 官方代码](https://github.com/HongkLin/TIDE)。`vendor/official/` 为固定提交的参考源码，保留原 [Apache 2.0](vendor/official/LICENSE)；
- [PixArt-α XL 512](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512) 和 [Mini-Transformer 权重](https://github.com/HongkLin/TIDE/releases/download/model_weights/TIDE_MiniTransformer.zip)。

## 数据 URL

| 数据 | URL | 使用方式 |
|---|---|---|
| TIDE 标注 | https://huggingface.co/datasets/hongk1998/TIDE/tree/main | `Training_TIDE_Data.UWDense.json` 与同名图像对应的深度、掩码、描述 |
| SUIM | https://huggingface.co/datasets/SatwikKambham/suim | train_val 1,488 张 + TEST 110 张（论文表 1 记 val） |
| UIIS | https://huggingface.co/datasets/LiamLian0727/UIIS | train 3,937 张，不用 val |
| USIS10K | https://huggingface.co/datasets/LiamLian0727/USIS10K | train 7,442 张、test 1,596 张，不用 val |

上游深度是基础模型预测的伪深度，不是米制真值。复制或再分发前遵守数据条款。论文全模型主训练 200K，这里目标是 30K 的消融，请勿混淆。生成器三路噪声预测 MSE 是训练误差，不是论文表 4 下游真实场景的 SILog、A.Rel、δ1、mIoU。以前的 0.212811、0.208210、0.206466、0.202192 是旧稿转录的末千步总 MSE，没有原始日志可以核对，不应当在本仓库当作实测结果。

## 文件

- `tide_l20/`：重建的适配层与接口草案，包括开关、数据预处理、采样、断点草稿。
- `train_30k.py`、`configs`、`check_results.py`：运行入口草案、配置与只读日志核验工具（在本轮重建中尚未补齐）；操作前先阅读 `STATUS.md`。
- `vendor/official/`：原作者参考实现、许可及说明。
- [PIPELINE.md](PIPELINE.md)：数据流、验证步骤及未完成的工程项。
