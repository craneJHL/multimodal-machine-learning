"""Run smoke checks and preview the default classification without moving originals."""

import json
from engine import D, TOPICS, db, index, organize, search, ROOT


def check():
    with db() as c:
        rows = dict(
            c.execute(
                "select kind,count(*) from files where model!='pending' group by kind"
            )
        )
    assert rows.get("paper", 0) >= 50 and rows.get("image", 0) >= 128, rows
    tests = {
        "incremental_papers": index(D / "library", "paper"),
        "incremental_images": index(D / "images", "image"),
    }
    assert tests["incremental_papers"]["skipped"] >= 50
    assert tests["incremental_images"]["skipped"] >= 128
    for k, q in [("paper", "自注意力机制和机器翻译"), ("image", "一只猫")]:
        r = search(q, k)
        tests[k] = [dict(x, text=x["text"][:180]) for x in r]
        assert all((ROOT / x["path"]).is_file() for x in r)
        print(k, tests[k][0], flush=True)
    tests["image_query"] = search("", "image", image=ROOT / tests["image"][0]["path"])[
        0
    ]["path"]
    tests["classify"] = organize(D / "library/1512.03385.pdf", TOPICS, True)
    assert tests["classify"]
    (ROOT / "docs" / "acceptance.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    check()
