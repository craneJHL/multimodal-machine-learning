"""Re-rank CLIP classes using a gallery that excludes all 50 suspects."""
import csv
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
K, TEMP, STRENGTH = 3, 0.07, 0.05
KS = [1, 3, 5, 7]
N = 50

def run():
    d = torch.load(ROOT/"data/features.pt", map_location="cpu", weights_only=True)
    data = json.loads((ROOT/"data/experiment_1_infos.json").read_text(encoding="utf-8"))
    names, classes = d["filenames"], d["labels"]
    assert names == [r["filename"] for r in data] and len(set(names)) == 441
    assert classes == sorted({r["annotation_cls"] for r in data}) and len(classes) == 97
    y = torch.tensor([classes.index(r["annotation_cls"]) for r in data])
    x, scores = d["images"].float(), d["similarity"].float()
    assert torch.allclose(x.norm(dim=1), torch.ones(len(names)), atol=1e-5)
    assert scores.shape == (441,97) and scores.isfinite().all()
    alt = scores.clone()
    alt[torch.arange(len(names)), y] = -torch.inf
    margin = alt.max(1).values - scores[torch.arange(len(names)), y]
    order = margin.argsort(descending=True, stable=True)
    query, gallery = order[:N], order[N:]
    assert not set(query.tolist()).intersection(gallery.tolist())
    sim = x[query] @ x[gallery].T
    ids = gallery[sim.argsort(dim=1, descending=True, stable=True)[:, :max(KS)]]
    cos = (x[query,None,:] * x[ids]).sum(-1)
    base = alt[query]
    predictions = {"clip": base.argmax(1)}
    for k in KS:
        for mode in ("uniform", "weighted"):
            weights = (torch.full_like(cos[:,:k], 1/k) if mode == "uniform"
                       else torch.softmax(cos[:,:k]/TEMP, dim=1))
            votes = torch.zeros_like(base).scatter_add_(1, y[ids[:,:k]], weights)
            fused = base + STRENGTH * votes
            predictions[f"{mode}_k{k}"] = fused.argmax(1)
            if mode == "weighted" and k == K:
                final, support, w = fused, votes, weights
    chosen = final.argmax(1)
    assert (chosen != y[query]).all()
    submission = [dict(filename=names[q], true_label=classes[c]) for q,c in zip(query,chosen)]
    (OUT/"noisy_labels_knn.json").write_bytes((json.dumps(submission,indent=2)+"\n").encode("utf-8"))
    with (OUT/"predictions.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", *predictions])
        for i,q in enumerate(query):
            writer.writerow([names[q], *(classes[p[i]] for p in predictions.values())])
    with (OUT/"decisions.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank","filename","annotation","detection_margin","clip","ensemble",
                         "clip_score_before","clip_score_after","support_before","support_after",
                         "fused_before","fused_after","changed"])
        for i,q in enumerate(query):
            a,b = predictions["clip"][i],chosen[i]
            writer.writerow([i+1,names[q],classes[y[q]],margin[q].item(),classes[a],classes[b],
                             base[i,a].item(),base[i,b].item(),support[i,a].item(),support[i,b].item(),
                             final[i,a].item(),final[i,b].item(),int(a!=b)])
    with (OUT/"neighbors.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename","neighbor_rank","neighbor","annotation","cosine","weight"])
        for i,q in enumerate(query):
            for j,n in enumerate(ids[i,:K]):
                writer.writerow([names[q],j+1,names[n],classes[y[n]],cos[i,j].item(),w[i,j].item()])
    info = dict(k=K,temperature=TEMP,strength=STRENGTH,gallery=len(gallery),queries=N,
                changed=int((chosen != predictions["clip"]).sum()))
    (OUT/"config.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)

if __name__ == "__main__":
    run()
