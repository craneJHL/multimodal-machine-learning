# 多模态机器学习课程作业

本仓库包含两次实验。每个目录都提供独立的运行说明、实验代码、报告和结果文件。

| 作业 | 实验报告 | 主要结果 | 代码与复现 |
| --- | --- | --- | --- |
| 一 · 多模态噪声标签检测 | [下载 Word 报告](Experiment1/实验报告.docx) | [50 条纠错结果](Experiment1/results/noisy_labels_knn.json) | [Experiment1](Experiment1/README.md) |
| 二 · 多模态智能知识库 | [阅读 PDF 报告](Experiment2/docs/OmniScholar.pdf) | [评测指标](Experiment2/docs/metrics.json) · [DeepSeek 逐篇预测与问答](Experiment2/docs/deepseek.json) | [Experiment2](Experiment2/README.md) |

## 作业一　基于 CLIP 与加权 KNN 的噪声标签检测

从 441 张图像中筛选 50 个疑似错标样本，并给出修正后的英文类别。仓库随附提取好的特征和标注，可直接用 CPU 复现近邻融合。文件名前缀分组得到的多数标签仅用于[代理评估](Experiment1/results/proxy_comparison.csv)，不能视为官方真值。

## 作业二　OmniScholar 多模态智能知识库

在 50 篇论文和 128 张图片上测试中文文献检索、以文搜图、自动分类和带引用的问答。30 个中文文献查询中，默认模式有 27 个在前五名找到指定论文。按六个主题的参考标签，BGE-M3 分对 35 篇，DeepSeek 分对 47 篇。

[命令行入口](Experiment2/main.py) · [运行验证记录](Experiment2/docs/acceptance.json) · [分类混淆矩阵](Experiment2/docs/deepseek-matrix.svg)

![作业二的中文文献查询、英文正文与页码定位](Experiment2/docs/papers.png)

## 复现说明

请分别进入对应目录，按各自 README 配置环境。两个实验都没有打包原始图片和预训练模型权重。作业二提供数据与模型下载脚本，使用云端问答时需自行配置 API 密钥。
