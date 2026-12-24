"""Download the assignment data and pinned ONNX weights. No training."""

from pathlib import Path
import hashlib, json, re, zipfile
import requests
from concurrent.futures import ThreadPoolExecutor

base = Path(__file__).resolve().parent
manifest = json.loads((base / "manifest.json").read_text())
repos = {
    "sig": "onnx-community/siglip2-base-patch16-224-ONNX",
    "clip": "Xenova/clip-vit-base-patch32",
    "bge": "Xenova/bge-m3",
}


def get(job):
    url, filename, expected = job
    p = base / filename
    if not p.resolve().is_relative_to(base):
        raise ValueError(filename)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if expected and hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(filename)
        return
    tmp = p.with_name(p.name + ".part")
    h = hashlib.sha256()
    with requests.get(url, stream=True, timeout=120) as r, tmp.open("wb") as f:
        r.raise_for_status()
        for data in r.iter_content(1024 * 1024):
            h.update(data)
            f.write(data)
    if expected and h.hexdigest() != expected:
        raise ValueError(filename + " SHA256 mismatch")
    if filename.endswith(".pdf") and not tmp.open("rb").read(5) == b"%PDF-":
        raise ValueError(filename)
    if filename.endswith(".zip") and not zipfile.is_zipfile(tmp):
        raise ValueError(filename)
    tmp.rename(p)
    print("OK", filename, flush=True)


if __name__ == "__main__":
    jobs = [
        ("https://arxiv.org/pdf/" + i, "data/raw/" + i + ".pdf", None)
        for i in re.findall(
            r"https://arxiv.org/pdf/([\d.]+)",
            (base / "assignment.md").read_text(encoding="utf8"),
        )
    ]
    jobs.append(
        (
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
            "data/coco.zip",
            None,
        )
    )
    for n, repo in repos.items():
        for fn in (
            ["model_quantized.onnx"]
            if n == "bge"
            else ["text_model_quantized.onnx", "vision_model_quantized.onnx"]
        ) + ["tokenizer.json"]:
            key = n + "/" + fn
            url = (
                "https://huggingface.co/"
                + repo
                + "/resolve/main/"
                + ("onnx/" if fn.endswith(".onnx") else "")
                + fn
            )
            jobs.append((url, "models/" + key, manifest.get(key, [None])[0]))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, jobs))
