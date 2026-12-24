# 实验一　多模态噪声标签检测

[实验报告](实验报告.docx) · [最终结果](results/noisy_labels_knn.json) · [方法对比](results/proxy_comparison.csv)

最终结果为 results/noisy_labels_knn.json。文件包含 50 组 filename 和 true_label，类别保留原始英文名称。results/noisy_labels.json 为 CLIP 基线输出。

## 使用随包特征复现

在解压后的 Experiment1 目录中使用 Python 3.10 和 PyTorch 2.5.1 或 2.6.0。此步骤使用 CPU，无需模型权重或原图。

```bash
python code/ensemble.py
python code/evaluate_knn.py
```

第一条命令读取 data 下的特征和标注，生成 KNN 结果及明细。第二条命令对照文件名前缀组内最常见的标签，生成 proxy_comparison.csv。参考标签仅用于评估。运行会更新 results 中同名文件。

- decisions.csv 记录每张候选图像在融合前后的类别与得分。
- neighbors.csv 列出近邻及其权重，config.json 记录默认参数。
- predictions.csv 给出各方案的逐图预测。

## 可选的完整推理

若要从图像开始复现，请另备原作业的 Experiment1_Image.zip，放在 Experiment1 根目录，将 OpenAI CLIP 权重 ViT-L-14-336px.pt 放入 models 目录。为控制体积，压缩包未收录原图和权重。

code/requirements-server.txt 记录原 Linux CUDA 环境的依赖版本。使用配有 NVIDIA GPU 的同类环境运行 python code/main.py 重新计算特征和 CLIP 基线，再执行上述两条命令。
