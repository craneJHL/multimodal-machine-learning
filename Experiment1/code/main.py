"""CLIP zero-shot noisy-label detection. Names are only used to look up files."""
import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

import clip
import torch
import torch.nn.functional as F
from PIL import Image

MODEL = Path("models/ViT-L-14-336px.pt")
SHA = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
os.chdir(Path(__file__).resolve().parents[1])
OUT = Path("results")
OUT.mkdir(exist_ok=True)
TEMPLATES = [
    "a photo of a {}.", "a close-up photo of a {}.", "a photo of the {}.",
    "a clear photo of a {}.", "a cropped photo of a {}."
]


def check_weights():
    h = hashlib.sha256()
    with MODEL.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != SHA:
        raise ValueError("CLIP checkpoint checksum mismatch")


def text_bank(labels, model):
    prompts, sizes = [], []
    for label in labels:
        aliases = list(dict.fromkeys(s.strip() for s in label.split(",") if s.strip()))
        group = [t.format(s) for s in aliases for t in TEMPLATES]
        prompts.extend(group)
        sizes.append(len(group))
    tokens = clip.tokenize(prompts)
    vectors = torch.cat([model.encode_text(x.cuda()).float() for x in tokens.split(64)])
    groups = F.normalize(vectors).split(sizes)
    bank = F.normalize(torch.stack([g.mean(0) for g in groups]))
    return bank.cpu(), len(prompts)


def image_bank(names, model, preprocess, batch=8):
    features = []
    with ZipFile("Experiment1_Image.zip") as archive:
        files = [f for f in archive.namelist() if f.startswith("Experiment1_Image/")
                 and f.lower().endswith(".jpeg")]
        assert len(files) == len(names) and set(files) == {"Experiment1_Image/"+n for n in names}
        for start in range(0, len(names), batch):
            tensors = []
            for n in names[start:start+batch]:
                with Image.open(io.BytesIO(archive.read("Experiment1_Image/"+n))) as im:
                    tensors.append(preprocess(im.convert("RGB")))
            batch_features = model.encode_image(torch.stack(tensors).cuda()).float()
            features.append(F.normalize(batch_features).cpu())
            if start % 80 == 0 or start+batch >= len(names):
                print("Images:", min(start+batch, len(names)), "/", len(names))
    return torch.cat(features)


@torch.inference_mode()
def main():
    start = time.monotonic()
    data = json.loads(Path("data/experiment_1_infos.json").read_text(encoding="utf8"))
    names = [r["filename"] for r in data]
    labels = sorted({r["annotation_cls"] for r in data})
    assert len(set(names)) == len(data) == 441 and len(labels) == 97
    y = torch.tensor([labels.index(r["annotation_cls"]) for r in data])
    print("GPU", os.environ.get("CUDA_VISIBLE_DEVICES","default"), torch.cuda.get_device_name())
    check_weights()
    model, preprocess = clip.load(str(MODEL), device="cuda", jit=False)
    model.eval()
    text, count = text_bank(labels, model)
    print(count, "prompts", text.shape)
    images = image_bank(names, model, preprocess)
    scores = images @ text.T
    assert scores.shape == (441, 97) and scores.isfinite().all()
    torch.save(dict(images=images, text=text, labels=labels, filenames=names,
                    similarity=scores), "data/features.pt")
    original = scores[torch.arange(len(names)), y]
    other = scores.clone()
    other[torch.arange(len(names)), y] = -torch.inf
    best, alt = other.max(1)
    margins = best - original
    order = margins.argsort(descending=True, stable=True).tolist()
    top = scores.argmax(1)
    records = [dict(rank=k, filename=names[i], annotation_cls=labels[y[i]],
                    clip_top1=labels[top[i]], best_alternative=labels[alt[i]],
                    original_score=original[i].item(), alternative_score=best[i].item(),
                    margin=margins[i].item(), selected=int(k <= 50))
               for k, i in enumerate(order, 1)]
    with (OUT/"all_scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    submission = [dict(filename=r["filename"], true_label=r["best_alternative"])
                  for r in records[:50]]
    info = dict(model=MODEL.stem, sha256=SHA, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, images=len(names), classes=len(labels),
                templates=TEMPLATES, prompt_count=count, selected=len(submission),
                top1_disagreements=(top != y).sum().item(),
                margin_50=records[49]["margin"], margin_51=records[50]["margin"],
                peak_gpu_mib=round(torch.cuda.max_memory_allocated()/2**20),
                seconds=round(time.monotonic()-start, 2))
    for filename, content in [("noisy_labels.json", submission), ("run_info.json", info)]:
        (OUT/filename).write_text(json.dumps(content, indent=2)+"\n", encoding="utf8")
    print(info)


if __name__ == "__main__":
    main()
