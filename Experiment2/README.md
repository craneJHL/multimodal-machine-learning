# OmniScholar · 多模态智能知识库

OmniScholar 将 PDF 和图片保存在本地文件库。输入中文问题可以查找英文论文及其对应页码，也可以通过场景描述检索图片。命令行与网页共用 Python 检索和归档逻辑。模型在本机或部署主机执行推理，无需训练。DeepSeek 只在配置密钥后参与生成和分类。

[五页实验报告（PDF）](docs/OmniScholar.pdf) · [逐篇预测、混淆矩阵与问答原文](docs/deepseek.json)

## 快速开始

使用 Python 3.10 和 Linux。在新的项目副本根目录执行以下命令。路径参数应在项目目录内，原始论文保留在 data/raw。下载脚本需要能连接 arXiv、GitHub 和 Hugging Face。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py
python main.py prepare
python verify.py data
python verify.py
python main.py index_papers data/library
python main.py index_images data/images
```

已提供网页构建产物 dist。若要修改界面，运行 npm ci --ignore-scripts 后执行 bash build.sh。前端使用 React、TypeScript、Tailwind CSS 和 esbuild。

```bash
# 随机生成一次访问令牌。仅本人持有，避免复制到共享文档。
export APP_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
printf 'http://127.0.0.1:8000/?access=%s\n' "$APP_TOKEN"
python main.py serve --port 8000
```

服务只监听回环地址。使用上一步输出的授权链接，成功后浏览器跳转到首页。远程部署时使用 SSH 本地转发，将浏览器链接端口改为本地端口。不要公开访问令牌。未设置 APP_TOKEN 时只适合单用户本地测试，网页密钥输入会禁用。

## 命令行评测

```bash
python main.py search_paper "如何使用自注意力进行机器翻译" --k 5
python main.py search_paper "图像分割" --files-only
python main.py search_image "一只猫" --k 5
python main.py search_image "a person riding a bicycle" --files-only
# 使用临时工作副本演示归档。不要直接移动原始数据。
cp data/raw/1512.03385.pdf data/inbox/demo.pdf
python main.py add_paper data/inbox/demo.pdf --topics "CV,NLP,RL" --preview
python main.py add_paper data/inbox/demo.pdf --topics "CV,NLP,RL"
python main.py undo
python main.py organize_papers data/inbox --topics "CV,NLP,Multimodal,Generative,RL,Embodied_AI" --preview
python main.py organize_papers data/inbox --topics "CV,NLP,Multimodal,Generative,RL,Embodied_AI"
```

归档将文件移到 data/library/主题。遇到同名文件自动添加序号。每次 undo 恢复最近一次移动。保持原文件和目标文件可写，归档期间避免同时从其他进程更新索引。新增 PDF 可通过网页导入后在智能整理中选择待整理的上传文件。对已有内容重复建库会跳过路径、修改时间、文件大小和模型均未变化的条目。

## 网页使用

- 工作台显示已导入的论文、图片和分类统计。未建好向量的文件会计入待处理提示。
- 文献库点击搜索结果可打开对应页。浏览器的 PDF 阅读器需支持页码锚点。
- 图像库支持以文搜图、查看大图和寻找相似图片。
- AI 问答可以搜索整个知识库或指定文献，支持总结、生成阅读笔记和查看引用。若要比较多篇论文，在全部论文范围内提出问题。
- 在系统设置输入 DeepSeek 密钥后点击应用。测试连接会发起一次简短 API 调用。留空应用或重启服务即可清除进程中的密钥。调用将发送问题、命中文本片段或待分类的标题和摘要，可能产生费用。分类请求失败会回退到本地分类，可根据 reason 字段识别。
- CLI 使用独立环境变量，网页配置不会传给其他进程。可通过 DEEPSEEK_MODEL 指定账号可用的模型名。

```bash
read -rs DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
python main.py ask "请比较 ViT 和 ResNet 的图像处理方式，给出引用"
unset DEEPSEEK_API_KEY
```

## 模型与数据

- PyMuPDF 按页提取文字，每段最多 260 个空白分隔词，步长 220。每段加入论文标题，BGE-M3 输入截断至 512 tokens，使用首个 token 的归一化向量。扫描件没有 OCR 时需另行处理。
- 文本检索比较 BM25、BGE-M3 和 RRF 融合。两条检索路径分别取最多 100 个片段，按排名倒数求和，按论文去重。界面显示的相似度为向量余弦分数，排序还可能受到关键词匹配影响。
- 图像使用 SigLIP 2 Base 224，基线为 CLIP ViT-B/32。视觉和文本编码分别运行，按归一化向量点积排序。
- ONNX Runtime 通过 CPU 执行量化模型。模型仓库分别为 Xenova/bge-m3、onnx-community/siglip2-base-patch16-224-ONNX 和 Xenova/clip-vit-base-patch32。manifest.json 记录模型权重的 SHA-256。
- ChromaDB 持久化向量、文本片段、页码与路径，SQLite 记录文件状态、移动历史和 API 用量。索引与原始数据均不进入代码仓库。CLI 和 Web 避免并发写同一 Chroma 数据库。
- 课程附录数据为 50 篇 arXiv 论文和 COCO128 全部图片。标签只用于离线评测。数据来源见 [课程说明](assignment.md)。

## 实验与演示

```bash
python smoke.py
python acceptance.py
python main.py evaluate
python report.py
```

smoke.py 使用项目内独立测试目录，验证增量索引、单篇移动、批量整理、检索、撤销、路径保护和模拟流式回答解析。acceptance.py 针对课程数据生成 [检索和归档预览](docs/acceptance.json)。评测明细见 [metrics.json](docs/metrics.json)。

### 实验结果

本次使用 Linux 服务器上的 ONNX Runtime CPU 后端，每个模型会话使用 4 个算子内线程。50 篇英文论文共 1,672 页，生成 4,769 个文本向量。首次运行和恢复后分别写入 40 和 10 篇，索引进程累计用时约 40 分 44 秒，其中包括暂停前未完成的计算。恢复时跳过已索引的 40 篇。128 张图片首次入库共 34.6 秒。未使用 GPU。PDF 解析器报告过两次嵌入色彩配置警告，50 篇均成功提取了文本。

| 论文检索模式 | 首位命中 | 前五命中 | MRR@10 | 平均耗时 |
|---|---:|---:|---:|---:|
| BM25 | 0/30 | 0/30 | 0 | 28.94 ms |
| BGE-M3 | 23/30 | 27/30 | 0.8172 | 49.63 ms |
| RRF 混合 | 23/30 | 26/30 | 0.7983 | 75.84 ms |
| 默认自动模式 | 23/30 | 27/30 | 0.8194 | 56.97 ms |

中文查询与英文正文很少共享关键词，纯 BM25 在本组问题上没有命中指定论文。融合时少数包含中文字符的英文技术报告容易排到前面。为此，默认模式对含汉字的查询使用向量排序，其他查询采用混合排序，并降低密集引用列表的权重。例如“只通过注意力实现机器翻译”的首条结果从第 10 页变为介绍方法的第 2 页。自动模式根据同一组样例调整，表中的复测结果不属于独立测试集。使用 --mode dense、--mode bm25 或 --mode hybrid 可以单独复现基线。

六类本地分类正确 35/50，准确率 70.0%，Macro-F1 为 0.6938，平均每篇约 641 ms。多模态论文 10/10 命中，语言类只有 4/10 命中，其中 5 篇被归入强化学习。部分语言模型论文也讨论强化学习，单一主标签和首屏文本截取都可能影响结果。批量归档前建议查看预览。

### 命令行运行截图

以下截图展示同一查询的文件列表和页码定位，以及残差网络的正文片段。

![按语义检索文献](docs/papers.png)

下图展示临时测试库的单篇移动、撤销、批量整理，以及对 ResNet 原文工作副本的分类预览。测试库与课程数据分开，路径检查与流式解析也在这里验证。模拟流式测试不调用云端。

![归档与回滚实测](docs/organize.png)

第二张图展示中文搜图和重复导入。返回的前两张图片均有 COCO 猫类标注。重复导入时跳过 128 个未改变的文件。

![图像检索和去重](docs/images.png)

### 图文搜索

从 COCO128 实际出现的类别中按包含该类别的图片数量选前 30 类，采用同一类别的中英文查询。Hit@5 统计前五张中至少有一张标注正确的查询比例。Recall@5 先计算各类前五名命中数占该类所有相关图片的比例，再做宏平均。两者含义不同。高频类别可能有超过五张相关图片，召回率上限会受限。

中文查询的 Hit@5 为 SigLIP 2 86.67%、CLIP 23.33%，英文分别为 93.33%、76.67%。英文 Recall@5 则是 CLIP 36.15%、SigLIP 2 33.21%。因此对中英文混合使用的资料库选用 SigLIP 2。批量推理耗时包含模型首次加载的影响，不能直接推算交互延迟。

![图像检索对比](docs/image.svg)

### 论文与分类

30 个中文问题各指定一篇主要参考论文。Recall@1、Recall@5 均按该参考论文是否入榜计算。MRR@10 对前十名内的倒数排名取平均，未命中计零。预设标签按附录主题顺序分为视觉、语言、多模态、生成、强化学习与具身智能，最后十篇中前四篇标为强化学习，其余标为具身智能。跨领域论文可能存在多个合理分类。

![论文检索对比](docs/papers.svg)

![分类混淆矩阵](docs/matrix.svg)

实验仅覆盖课程样本和手工设计的查询，不代表通用模型排名。计时受共享服务器负载和冷启动影响。



## DeepSeek 实测结果

两种方法使用相同的 50 篇论文，输入为标题和首页提取文本的前 1,800 个字符。云端请求使用模型名 deepseek-chat，返回一个候选标签和理由。采用预览模式，未移动课程原件。全部 50 次分类都成功返回，未计入本地回退结果。

| 分类方式 | 正确数 | Accuracy | Macro-F1 | 平均每篇 |
|---|---:|---:|---:|---:|
| BGE-M3 | 35/50 | 70.0% | 0.6938 | 641 ms |
| DeepSeek | 47/50 | 94.0% | 0.9235 | 898 ms |

DeepSeek 比本地模型多分类正确 12 篇。语言类从 4/10 提升到 9/10。DeepSeek-R1 的参考标签为 NLP，预测为 RL。V-JEPA 2 和 V-JEPA 2.1 的参考标签均为具身智能，分别预测为多模态与视觉。跨领域论文可能有多个合理标签。云端时间含 HTTP 请求与网络等待，本地为进程内计时。

![DeepSeek 分类混淆矩阵](docs/deepseek-matrix.svg)

### 真实问答核验

限定在 Attention Is All You Need 中提问“请用中文介绍 Transformer 的核心结构，列出支持论述的引文编号”。回答引用第 2 页。核对原文后确认，该页支持模型不依赖循环、用注意力建立全局依赖以及易于并行化的描述。检索按论文去重，仅提供一个片段，回答因此指出尚缺编码器和解码器等结构细节。后续可在单篇问答中保留多个互补的片段。该例只核验引用和证据边界，未估计总体问答准确率。

本轮一次问答与 50 次分类的服务计数增加 25,994 个 token，不包括原有的 9 个测试 token。实际费用以 API 账单为准。

## 复现 DeepSeek 评测

如需复现实验，先在上述终端导出 APP_TOKEN，启动网页并在设置中输入密钥。在另一个持有相同 APP_TOKEN 的终端运行以下命令。请在批量移动论文之前执行。脚本会向已配置的服务提交一次问答和 50 次分类预览，按 API 用量收费。若返回本地回退结果则暂停，避免混入云端指标。重跑会复用 storage/deepseek-preview.json 已完成的条目。

```bash
python cloud_eval.py --port 8000
python report.py
```

分类参照标签遵循同一六类划分。程序输出 docs/deepseek.json，包含分类指标、混淆矩阵和示例回答。仅在获得真实响应后记录云端结果。
