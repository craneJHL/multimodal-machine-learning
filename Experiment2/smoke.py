"""Exercise file management against disposable project-local files only."""

import tempfile, os, json
import engine as e
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

os.environ.pop("DEEPSEEK_API_KEY", None)
(e.ROOT / "tmp").mkdir(exist_ok=True)
root = Path(tempfile.mkdtemp(dir=e.ROOT / "tmp"))
e.D = root / "data"
e.DB = root / "storage"
e.DB.mkdir()
e.D.mkdir()
with e.db() as c:
    c.executescript(
        "create table files(path text primary key,kind text,title text,stamp text,model text);create table moves(src text,dst text,reason text); create table usage(tokens integer);"
    )
p = e.D / "sample.pdf"
with e.pymupdf.open() as pdf:
    pdf.new_page().insert_text(
        (40, 60),
        "Object detection and image recognition with neural networks in computer vision.",
    )
    pdf.save(p)
assert e.index(p, "paper")["added"] == 1
assert e.index(p, "paper")["skipped"] == 1
print("Index + deduplication OK")
r = e.search("目标检测")
assert r and r[0]["page"] == 1
print("Page 1:", r[0]["text"])
ts = "CV,NLP"
assert e.organize(p, ts, True) and p.exists()
record = e.organize(p, ts)[0]
assert not p.exists() and e.search("object detection")[0]["path"] == record["dst"]
print("Move and search", record)
assert e.undo() and p.exists()
assert e.search("object detection")[0]["path"] == e.rel(p)
print("Undo OK")
p2 = e.D / "other.pdf"
e.shutil.copy(p, p2)
assert len(e.organize(e.D, ts)) == 2
print("Batch OK")
for bad in ["../escape", "/root"]:
    try:
        e.organize(e.D, bad, True)
    except ValueError:
        continue
    raise AssertionError("path check failed")
print("Path checks OK")


def fake(*args, **kwargs):
    from contextlib import nullcontext

    assert kwargs["stream"]
    return nullcontext(
        SimpleNamespace(
            raise_for_status=lambda: None,
            iter_lines=lambda: [
                b'data: {"choices":[{"delta":{"content":"OK"}}]}',
                b"data: [DONE]",
            ],
        )
    )


with (
    patch.dict(os.environ, {"DEEPSEEK_API_KEY": "mock"}),
    patch.object(e.requests, "post", fake),
):
    replies = [json.loads(line) for line in e.stream("object detection")]
    assert replies[0]["refs"] and replies[1]["delta"] == "OK"
    print("Simulated streaming parse OK")
