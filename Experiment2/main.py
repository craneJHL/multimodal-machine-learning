import argparse, secrets, sys
from engine import *


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices="index_papers index_images add_paper organize_papers search_paper search_image ask prepare evaluate serve undo".split(),
    )
    parser.add_argument("value", nargs="?")
    parser.add_argument("--topics", default=TOPICS)
    parser.add_argument("--files-only", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--mode", choices=["auto", "dense", "bm25", "hybrid"], default="auto"
    )
    parser.add_argument("--k", type=int, default=5)
    a = parser.parse_args()
    x, v = a.action, a.value
    if x == "serve":
        import uvicorn

        uvicorn.run(app, host="127.0.0.1", port=a.port, access_log=False)
        return
    if x == "prepare":
        return catalog()
    if x == "evaluate":
        from evaluate import run

        return run()
    if x == "undo":
        return undo()
    if not v:
        parser.error("缺少路径或问题")
    if x.startswith("index"):
        return index(v, "paper" if x == "index_papers" else "image")
    if x in ["add_paper", "organize_papers"]:
        return organize(v, a.topics, a.preview)
    if x == "ask":
        return answer(v)
    r = search(v, x[7:], a.k, mode=a.mode if x == "search_paper" else "auto")
    return [i["path"] for i in r] if a.files_only else r


from fastapi import FastAPI, Request, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
secret = os.environ.get("APP_TOKEN", "")


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST" and request.headers.get("x-local") != "1":
        return JSONResponse({}, 403)
    if secret and not secrets.compare_digest(request.cookies.get("omni", ""), secret):
        if not secrets.compare_digest(
            request.query_params.get("access", "").encode(), secret.encode()
        ):
            return JSONResponse({"error": "请使用授权链接"}, 403)
        from fastapi.responses import RedirectResponse

        r = RedirectResponse("/")
        r.set_cookie("omni", secret, httponly=True, samesite="strict")
        return r
    return await call_next(request)


def library(p):
    a = safe(ROOT / p)
    if not any(
        a.is_relative_to(D / q) for q in ["library", "images", "uploads", "inbox"]
    ):
        raise ValueError("不可访问的文件")
    return a


@app.get("/file")
def file(p: str):
    a = library(p)
    if a.suffix.lower() not in [".pdf", ".jpg", ".png", ".jpeg", ".webp"]:
        raise HTTPException(404)
    return FileResponse(a)


@app.post("/upload")
def upload(file: UploadFile):
    ext = Path(file.filename).suffix.lower()
    if ext not in [".pdf", ".jpg", ".png", ".jpeg", ".webp"]:
        raise HTTPException(400)
    dest = D / ("inbox" if ext == ".pdf" else "images") / Path(file.filename).name
    if dest.is_symlink() or dest.exists():
        raise HTTPException(409, "同名文件已存在")
    with dest.open("xb") as f:
        shutil.copyfileobj(file.file, f)
    catalog()
    return index(dest, "paper" if ext == ".pdf" else "image")


@app.post("/api")
def api(body: dict):
    action = body.get("action")
    q = body.get("q", "").strip()
    scope = body.get("scope", "")
    try:
        if action == "key":
            if not secret:
                raise ValueError("请先设置 APP_TOKEN 再启用网页密钥输入")
            if q:
                os.environ["DEEPSEEK_API_KEY"] = q
            else:
                os.environ.pop("DEEPSEEK_API_KEY", None)
            return bool(q)
        if action == "status":
            with db() as c:
                files = [
                    dict(path=p, title=t, kind=k)
                    for p, t, k in c.execute(
                        "select path,title,kind from files order by rowid desc"
                    )
                ]
                pending = c.execute(
                    "select count(*) from files where model='pending'"
                ).fetchone()[0]
                usage = c.execute(
                    "select coalesce(sum(tokens),0) from usage"
                ).fetchone()[0]
            report = DB / "report.json"
            return dict(
                pending=pending,
                files=files,
                usage=usage,
                api=bool(os.getenv("DEEPSEEK_API_KEY")),
                text=TEXT,
                vision=VISION,
                raw=len(list((D / "raw").glob("*.pdf"))),
                report=json.loads(report.read_text()) if report.exists() else {},
            )
        if action == "stream":
            return StreamingResponse(
                stream(q, scope), media_type="application/x-ndjson"
            )
        if action == "test":
            return ask("请仅回复 OK")
        if action == "ask":
            return answer(q, scope)
        if action in ("paper", "image"):
            return search(
                q,
                action,
                12,
                image=library(scope) if action == "image" and scope else None,
            )
        if action == "undo":
            return undo()
        if action == "index":
            return [
                index(D / "library", "paper"),
                index(D / "images", "image"),
                index(D / "inbox", "paper"),
            ]
        if action == "organize":
            folder = library(scope) if scope else D / "library"
            if not any(folder.is_relative_to(D / x) for x in ("library", "inbox")):
                raise ValueError("只能整理文献")
            return organize(folder, q or TOPICS, body.get("preview", True))
        raise ValueError("未知操作")
    except Exception as e:
        return JSONResponse({"error": str(e)[:320]}, 400)


if (ROOT / "dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "dist", html=True))
if __name__ == "__main__":
    value = cli()
    if value is not None:
        print(json.dumps(value, ensure_ascii=False, indent=2))
