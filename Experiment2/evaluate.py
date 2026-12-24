from engine import *
import collections

questions = [
    (0, "深层网络如何利用残差连接缓解退化"),
    (1, "把图片切分成小块当成词处理"),
    (2, "单次前向传播实时检测目标"),
    (3, "使用集合预测进行端到端物体检测"),
    (4, "实例分割的掩码分支"),
    (5, "掩码自编码器如何重建遮挡的图像"),
    (10, "只通过注意力实现机器翻译"),
    (11, "双向预训练和掩码语言建模"),
    (12, "大语言模型的少样本学习能力"),
    (13, "孪生网络学习句子表示"),
    (14, "开放域问答中的稠密段落召回"),
    (15, "将外部知识检索与生成相结合"),
    (20, "自然语言监督下学习可迁移视觉表示"),
    (21, "利用图像描述过滤噪声训练数据"),
    (22, "冻结图像编码器并引入查询变换器"),
    (23, "交错图文序列的少样本视觉语言模型"),
    (24, "视觉指令微调"),
    (25, "图文预训练使用独立的二元损失"),
    (30, "如何使用重参数化技巧进行变分推断"),
    (31, "生成器和判别器的对抗训练"),
    (32, "逐步加噪再学习反向去噪"),
    (33, "非马尔可夫隐式采样加速扩散"),
    (34, "压缩潜在空间中的高分辨率图像生成"),
    (35, "用变换器替代扩散网络的卷积骨干"),
    (40, "用深度强化学习玩雅达利游戏"),
    (41, "裁剪策略梯度目标函数"),
    (42, "最大熵离策略连续控制"),
    (44, "把互联网学到的知识迁移到机器人控制"),
    (45, "开源视觉语言动作模型"),
    (46, "用流匹配实现通用机器人控制"),
]
classes = "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush".split()
zh = "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计费器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪 运动球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 钟 花瓶 剪刀 泰迪熊 吹风机 牙刷".split()


def image_truth():
    gt = collections.defaultdict(set)
    with zipfile.ZipFile(D / "coco.zip") as z:
        for n in z.namelist():
            if "/labels/train2017/" in n and n.endswith(".txt"):
                for line in z.read(n).splitlines():
                    if line.strip():
                        gt[int(line.split()[0])].add(Path(n).stem)
    return gt


def classification(pairs):
    names = TOPICS.split(",")
    matrix = np.zeros((6, 6), int)
    for i, t in pairs:
        matrix[i, names.index(t)] += 1
    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return {
        "Accuracy": round(float(matrix.trace() / matrix.sum()), 4),
        "Macro-F1": round(float(f1.mean()), 4),
    }, matrix.tolist()


def group(i):
    return min(i // 10, 4) if i < 44 else 5


def run():
    report = {}

    def save():
        tmp = DB / "report.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        tmp.replace(DB / "report.json")
        print(list(report)[-1], list(report.values())[-1], flush=True)

    paths = sorted((D / "images").glob("*.jpg"))
    gt = image_truth()
    for n in ["sig", "clip"]:
        if not all(
            (model(n) / (s + "_model_quantized.onnx")).exists()
            for s in ["text", "vision"]
        ):
            continue
        start = time.perf_counter()
        vectors = np.vstack(
            [visual(paths[k : k + 4], n) for k in range(0, len(paths), 4)]
        )
        elapsed = time.perf_counter() - start
        ids = sorted(gt, key=lambda i: (-len(gt[i]), i))[:30]
        for lang in ["中文", "English"]:
            queries = [
                "一张有" + zh[i] + "的照片"
                if lang == "中文"
                else "a photo of a " + classes[i].replace("_", " ")
                for i in ids
            ]
            start = time.perf_counter()
            scores = encode(queries, n, True) @ vectors.T
            latency = (time.perf_counter() - start) * 1000 / len(ids)
            hits = []
            rec = []
            for i, line in zip(ids, scores):
                top = {paths[k].stem for k in np.argsort(-line)[:5]}
                hits.append(bool(top & gt[i]))
                rec.append(len(top & gt[i]) / len(gt[i]))
            report[n + " · " + lang] = {
                "Hit@5": round(float(np.mean(hits)), 4),
                "Recall@5": round(float(np.mean(rec)), 4),
                "批量每条 ms": round(latency, 2),
                "图片编码 s": round(elapsed, 2),
            }
            save()
    with db() as c:
        if (
            c.execute("select count(*) from files where model=?", (TEXT,)).fetchone()[0]
            < 50
        ):
            return report
    for mode in ["bm25", "dense", "hybrid", "auto"]:
        ranks = []
        search("warm up", mode=mode)
        start = time.perf_counter()
        for i, q in questions:
            r = search(q, mode=mode, k=10)
            ranks.append(
                next(
                    (
                        j
                        for j, x in enumerate(r, 1)
                        if Path(x["path"]).stem == list(titles)[i]
                    ),
                    999,
                )
            )
        a = np.array(ranks)
        report[mode] = {
            "Recall@1": round(float((a == 1).mean()), 4),
            "Recall@5": round(float((a <= 5).mean()), 4),
            "MRR@10": round(float(np.where(a <= 10, 1 / a, 0).mean()), 4),
            "平均 ms": round((time.perf_counter() - start) * 1000 / len(a), 2),
        }
        save()
    pairs = []
    classify_start = time.perf_counter()
    for i, p in enumerate(titles):
        category, _ = classify(D / "raw" / (p + ".pdf"), TOPICS.split(","), True)
        pairs.append((group(i), category))
    report["BGE-M3 分类"], matrix = classification(pairs)
    report["BGE-M3 分类"]["平均 ms"] = round(
        (time.perf_counter() - classify_start) * 1000 / len(pairs), 2
    )
    (DB / "confusion.json").write_text(json.dumps(matrix))
    save()
    return report


if __name__ == "__main__":
    run()
