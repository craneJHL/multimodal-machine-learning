"""Optional, billed, web-session evaluation. Run after enabling DeepSeek in Settings."""

from engine import ROOT, DB, TOPICS, titles
from evaluate import classification, group
import os, argparse, json, time, requests

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
session = requests.Session()
session.trust_env = False
session.headers["x-local"] = "1"
session.cookies.set(
    "omni", os.getenv("APP_TOKEN") or (ROOT / ".access").read_text().strip()
)


def call(action, **kwargs):
    r = session.post(
        f"http://127.0.0.1:{args.port}/api",
        json=dict(action=action, **kwargs),
        timeout=140,
    )
    if not r.ok:
        raise RuntimeError(r.text[:200])
    return r.json()


info = call("status")
assert info["api"], "需要在网页配置 DeepSeek"
work = DB / "deepseek-preview.json"
rows = json.loads(work.read_text()) if work.exists() else {}
if "answer" not in rows:
    a = call(
        "ask",
        q="请用中文介绍 Transformer 的核心结构，列出支持论述的引文编号。",
        scope="data/library/1706.03762.pdf",
    )
    assert a["refs"] and a["answer"]
    rows["answer"] = {
        "summary": a["answer"],
        "references": [dict(title=r["title"], page=r["page"]) for r in a["refs"]],
    }
    work.write_text(json.dumps(rows, ensure_ascii=False))
for i, arxiv in enumerate(titles):
    if arxiv in rows:
        continue
    t = time.perf_counter()
    result = call("organize", scope=f"data/library/{arxiv}.pdf", q=TOPICS, preview=True)
    if not result or result[0]["reason"].startswith("bge ·"):
        raise RuntimeError("分类发生本地回退，暂停评测")
    category = result[0]["dst"].split("/")[-2]
    rows[arxiv] = dict(category=category, seconds=time.perf_counter() - t)
    work.write_text(json.dumps(rows, ensure_ascii=False))
    print(i + 1, arxiv, category, flush=True)
metrics, matrix = classification(
    [(group(i), rows[arxiv]["category"]) for i, arxiv in enumerate(titles)]
)
metrics["平均 ms"] = round(
    1000 * sum(rows[a]["seconds"] for a in titles) / len(titles), 1
)
(ROOT / "docs" / "deepseek.json").write_text(
    json.dumps(
        dict(
            metrics=metrics,
            confusion=matrix,
            answer=rows["answer"],
            predictions=[
                dict(
                    arxiv=arxiv,
                    title=titles[arxiv],
                    reference=TOPICS.split(",")[group(i)],
                    prediction=rows[arxiv]["category"],
                    milliseconds=round(1000 * rows[arxiv]["seconds"], 2),
                )
                for i, arxiv in enumerate(titles)
            ],
        ),
        ensure_ascii=False,
        indent=2,
    )
)
print(metrics)
