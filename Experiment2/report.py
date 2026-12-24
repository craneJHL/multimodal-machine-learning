"""Refresh demonstration figures from recorded experiment results."""

from pathlib import Path
import json, html

root = Path(__file__).resolve().parent
docs = root / "docs"
docs.mkdir(exist_ok=True)


def save(name, items):
    body = "".join(items)
    (docs / name).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 390"><rect width="100%" height="100%" fill="#fafaff" rx="18"/><g font-family="Arial,sans-serif" fill="#262541">'
        + body
        + "</g></svg>"
    )


def label(x, y, value, size=15):
    return f'<text x="{x}" y="{y}" font-size="{size}">{html.escape(str(value))}</text>'


def chart(data, names, keys, out, title):
    items = [label(26, 36, title, 20)]
    for j, key in enumerate(keys):
        x = 26 + j * 172
        items += [
            f'<rect x="{x}" y="56" width="15" height="15" fill="{colors[j]}"/>',
            label(x + 22, 69, key),
        ]
    for i, name in enumerate(names):
        y = 103 + i * 72
        items.append(label(26, y + 14, name))
        for j, key in enumerate(keys):
            v = data[name][key]
            w = 480 * v
            items += [
                f'<rect x="190" y="{y + 21 * j}" width="{w}" height="16" fill="{colors[j]}" rx="3"/>',
                label(200 + w, y + 13 + 21 * j, f"{100 * v:.1f}%", 13),
            ]
    save(out, items)


colors = ["#5347d8", "#1aa696", "#cc732c"]
data = json.loads((root / "storage/report.json").read_text())
chart(
    data,
    ["sig · 中文", "sig · English", "clip · 中文", "clip · English"],
    ["Hit@5", "Recall@5"],
    "image.svg",
    "COCO128   /   30 paired queries",
)
if "hybrid" in data:
    chart(
        data,
        ["bm25", "dense", "hybrid", "auto"],
        ["Recall@1", "Recall@5", "MRR@10"],
        "papers.svg",
        "Paper retrieval   /   30 Chinese queries",
    )


def draw_matrix(matrix, name, heading):
    items = [label(24, 34, heading + "   /   reference rows, predicted columns", 20)]
    names = ["CV", "NLP", "Multi", "Gen", "RL", "Embodied"]
    for i, n in enumerate(names):
        items += [label(25, 100 + 48 * i, n), label(145 + 100 * i, 65, n)]
        for j, v in enumerate(matrix[i]):
            x = 130 + j * 100
            y = 73 + 48 * i
            items += [
                f'<rect x="{x}" y="{y}" width="95" height="44" rx="5" fill="#6554de" opacity="{min(0.65, 0.05 + 0.06 * v)}"/>',
                label(x + 38, y + 27, v),
            ]
    save(name, items)


if (root / "storage/confusion.json").exists():
    draw_matrix(
        json.loads((root / "storage/confusion.json").read_text()),
        "matrix.svg",
        "BGE-M3",
    )
if (docs / "deepseek.json").exists():
    cloud = json.loads((docs / "deepseek.json").read_text())
    draw_matrix(cloud["confusion"], "deepseek-matrix.svg", "DeepSeek")
    data["DeepSeek 分类"] = cloud["metrics"]
    tmp = root / "storage/report-cloud.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(root / "storage/report.json")
(docs / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
