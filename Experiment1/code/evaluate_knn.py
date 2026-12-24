"""Evaluate saved predictions only. The proxy never feeds the classifier."""
from pathlib import Path
import csv
import json
from collections import Counter, defaultdict

root = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parents[1] / "results"

def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))

def load_predictions(path):
    rows = load_json(path)
    predictions = {r["filename"]:r["true_label"] for r in rows}
    assert len(predictions) == len(rows) == 50
    return predictions

data = {r["filename"]:r["annotation_cls"] for r in load_json(root/"data/experiment_1_infos.json")}
base = load_predictions(root/"results/noisy_labels.json")
final = load_predictions(out/"noisy_labels_knn.json")
assert set(final) == set(base) and all(data[n] != c and c in data.values() for n,c in final.items())
with (out/"predictions.csv").open(newline="",encoding="utf8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(final) and {r["filename"] for r in rows} == set(final)
variant = "weighted_k" + str(load_json(out/"config.json")["k"])
assert all(r["clip"] == base[r["filename"]] and r[variant] == final[r["filename"]] for r in rows)
with (out/"neighbors.csv").open(newline="",encoding="utf8") as f:
    ns = list(csv.DictReader(f))
assert all(r["neighbor"] not in final and data[r["neighbor"]] == r["annotation"] for r in ns)
for n in final:
    neighbors = [r for r in ns if r["filename"] == n]
    assert len({r["neighbor"] for r in neighbors}) == load_json(out/"config.json")["k"]
    assert abs(sum(float(r["weight"]) for r in neighbors)-1) < 1e-5

groups = defaultdict(Counter)
for n,c in data.items():
    groups[n.split("_")[0]][c] += 1
assert len(groups) == 97 and all(list(g.values()).count(max(g.values())) == 1 for g in groups.values())
proxy = {n: groups[n.split("_")[0]].most_common(1)[0][0] for n in data}
assert set(proxy.values()) == set(data.values())
noise = {n for n in data if data[n] != proxy[n]}
hits = noise.intersection(final)
assert len(noise) == 50
print("Unofficial filename-based proxy, detected:",len(hits),"/",len(noise))
with (out/"proxy_comparison.csv").open("w",newline="",encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["method","detected","corrected","precision_at_50","joint_accuracy","changes_vs_clip"])
    for method in list(rows[0])[1:]:
        corrected = sum(r["filename"] in hits and r[method] == proxy[r["filename"]] for r in rows)
        changes = sum(r[method] != r["clip"] for r in rows)
        w.writerow([method,len(hits),corrected,len(hits)/50,corrected/len(noise),changes])
        print(method,corrected,"/",len(noise),"changes",changes)
