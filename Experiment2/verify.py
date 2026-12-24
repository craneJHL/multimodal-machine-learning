from engine import *
from evaluate import questions


def inspect():
    pages = 0
    for i, t in titles.items():
        p = D / "raw" / (i + ".pdf")
        with pymupdf.open(p) as doc:
            start = " ".join(doc[0].get_text().split())
            print(i, len(doc), t[:35], start[:90])
            pages += len(doc)
    print("Pages", pages)
    images = sorted((D / "images").glob("*.jpg"))
    for p in images:
        with Image.open(p) as im:
            im.verify()
    print("Images", len(images))
    assert len(images) == 128 and len(titles) == 50


def test():
    assert len(questions) == 30
    for p in ["..", "/etc/passwd", ROOT.parent / "other-project"]:
        try:
            safe(p)
        except ValueError:
            continue
        raise AssertionError(p)
    for n in [TEXT, VISION, "clip"]:
        print(n, tokenizer(n).encode("a photo of a cat").ids)
        for s in [""] if n == TEXT else ["text_", "vision_"]:
            net = session(n, s)
            print(
                [(i.name, i.shape) for i in net.get_inputs()],
                [(o.name, o.shape) for o in net.get_outputs()],
            )
        x = encode(["猫", "a photo of a cat"], n)
        assert x.shape[0] == 2 and np.allclose(np.linalg.norm(x, axis=1), 1)
        if n != TEXT:
            v = visual([next((D / "images").glob("*.jpg"))], n)
            assert v.shape[1] == x.shape[1]
    print("OK")


if __name__ == "__main__":
    import sys

    if "data" in sys.argv:
        inspect()
    else:
        test()
