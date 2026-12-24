import React, { useState as S, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Layers,
  LayoutGrid,
  Library,
  Images,
  Sparkles,
  Folders,
  ChartColumn,
  Settings,
  ArrowUpRight,
  Search,
  ArrowRight,
  FileText,
  Upload,
  Moon,
  Sun,
  Undo,
  RefreshCw,
  X,
} from "lucide-react";
const nav = [
  "工作台",
  "文献库",
  "图像库",
  "AI 问答",
  "智能整理",
  "实验分析",
  "系统设置",
];
const icons = [
  LayoutGrid,
  Library,
  Images,
  Sparkles,
  Folders,
  ChartColumn,
  Settings,
];
const link = (p) => "/file?p=" + encodeURIComponent(p);
async function post(action, q = "", scope = "", preview = true) {
  const r = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-local": "1" },
    body: JSON.stringify({ action, q, scope, preview }),
  });
  const v = await r.json();
  if (!r.ok) throw Error(v.error || "连接失败");
  return v;
}
function App() {
  const [page, P] = S(0),
    [data, D] = S<any>({ files: [] }),
    [dark, T] = S(false),
    [q, Q] = S(""),
    [res, R] = S<any>(null),
    [busy, B] = S(false),
    [error, E] = S(""),
    [scope, F] = S(""),
    [topics, U] = S("CV,NLP,Multimodal,Generative,RL,Embodied_AI"),
    [preview, V] = S(""),
    [kind, K] = S(1);
  const refresh = () =>
    post("status")
      .then(D)
      .catch((e) => E(e.message));
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 30000);
    return () => clearInterval(t);
  }, []);
  const papers = data.files.filter((x) => x.kind == "paper"),
    photos = data.files.filter((x) => x.kind == "image");
  function go(i) {
    if (busy) return;
    P(i);
    R(null);
    Q("");
    E("");
    F("");
    V("");
  }
  async function run(fn) {
    B(true);
    E("");
    try {
      R(await fn());
      await refresh();
    } catch (e) {
      E(e.message);
    } finally {
      B(false);
    }
  }
  async function chat() {
    const r = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-local": "1" },
      body: JSON.stringify({ action: "stream", q, scope }),
    });
    if (!r.ok || !r.body) throw Error("生成失败");
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let answer = "",
      refs = [],
      tail = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (tail + value).split("\n");
      tail = lines.pop() || "";
      for (const l of lines) {
        if (!l) continue;
        const a = JSON.parse(l);
        if (a.error) throw Error(a.error);
        if (a.refs) refs = a.refs;
        answer += a.delta || "";
        R({ answer, refs });
      }
    }
    return { answer, refs };
  }
  function submit(e) {
    e.preventDefault();
    const i = page || kind;
    P(i);
    if (i === 3) {
      R(null);
      run(chat);
      return;
    }
    run(() => post(["", "paper", "image", "ask"][i], q, scope));
  }
  const paper = (r) => (
    <button
      key={r.path}
      className="paper"
      onClick={() => {
        go(3);
        F(r.path);
        V(link(r.path) + "#page=" + (r.page || 1));
      }}
    >
      <span className="pdf">
        <FileText size={21} />
      </span>
      <span className="flex-1 min-w-0">
        <strong>{r.title}</strong>
        <small>
          {r.page ? "第 " + r.page + " 页 · " : ""}
          {r.path.split("/").slice(-2).join(" / ")}
        </small>
        {r.text && <p>{r.text.slice(0, 280)}…</p>}
      </span>
      <ArrowUpRight size={18} />
    </button>
  );
  const gallery = (items) => (
    <div className="gallery">
      {items.map((r) => (
        <article key={r.path}>
          <img
            loading="lazy"
            src={link(r.path)}
            onClick={() => V(link(r.path))}
          />
          <button
            onClick={() => {
              P(2);
              run(() => post("image", "", r.path));
            }}
          >
            相似图片 ↗
          </button>
          {r.similarity != null && <small>{r.similarity}</small>}
        </article>
      ))}
    </div>
  );
  const form = (
    <form onSubmit={submit}>
      <Search size={20} />
      <input
        required
        value={q}
        onChange={(e) => Q(e.target.value)}
        placeholder={
          [
            "",
            "搜索论文标题、方法或研究问题",
            "描述你想找的画面",
            "向知识库提问，或让 AI 比较论文",
          ][page || kind]
        }
      />
      <button disabled={busy} className="primary">
        <ArrowRight size={20} />
      </button>
    </form>
  );
  const groups = Object.entries(
    papers.reduce((o, r) => {
      const n = r.path.split("/").at(-2);
      o[n] = (o[n] || 0) + 1;
      return o;
    }, {}),
  );
  return (
    <div className={dark ? "dark shell" : "shell"}>
      <aside>
        <h1>
          <Layers size={30} />
          OmniScholar
        </h1>
        <small>个人知识空间</small>
        {nav.map((s, i) => {
          const Icon = icons[i];
          return (
            <button
              disabled={busy}
              key={i}
              onClick={() => go(i)}
              className={i === page ? "active" : ""}
            >
              <Icon size={19} />
              {s}
            </button>
          );
        })}
        <footer>
          <span>●</span> 服务器本地运行
          <small>DeepSeek · {data.api ? "已配置" : "未配置"}</small>
        </footer>
      </aside>
      <main>
        <header>
          <b>{nav[page]}</b>
          <div className="flex items-center gap-4">
            <button onClick={() => T(!dark)}>
              {dark ? <Sun /> : <Moon size={19} />}
            </button>
            <button onClick={refresh}>
              <RefreshCw size={18} />
            </button>
            <label className="primary">
              <Upload size={16} /> 导入文件
              <input
                hidden
                type="file"
                multiple
                accept=".pdf,.png,.jpeg,.jpg,.webp"
                onChange={(e) => {
                  const files = Array.from(e.target.files);
                  e.target.value = "";
                  run(async () => {
                    for (const file of files) {
                      let body = new FormData();
                      body.append("file", file);
                      let r = await fetch("/upload", {
                        method: "POST",
                        headers: { "x-local": "1" },
                        body,
                      });
                      let v = await r.json();
                      if (!r.ok || v.errors?.length)
                        throw Error(v.detail || JSON.stringify(v.errors));
                    }
                    return null;
                  });
                }}
              />
            </label>
          </div>
        </header>
        {data.pending > 0 && (
          <div className="notice">
            {data.pending} 个文件等待向量索引 · 可浏览原文和图片
          </div>
        )}
        {busy && <div className="notice">正在处理，请稍候…</div>}
        {error && <div className="notice">{error}</div>}
        {page === 0 && (
          <>
            <section className="hero">
              <div className="orbit" />
              <small>OMNISCHOLAR / RESEARCH SPACE</small>
              <h2>今天想探索什么？</h2>
              <div className="tabs">
                {[1, 2, 3].map((i) => (
                  <button
                    key={i}
                    onClick={() => K(i)}
                    className={kind === i ? "selected" : ""}
                  >
                    {nav[i]}
                  </button>
                ))}
              </div>
              {form}
            </section>
            <div className="stats">
              {[
                ["已导入论文", papers.length, 1],
                ["图像素材", photos.length, 2],
                [
                  "已分类主题",
                  groups.filter(([n]) => !["library", "inbox"].includes(n))
                    .length,
                  4,
                ],
              ].map(([s, n, i]: any) => (
                <button key={s} onClick={() => go(i)}>
                  <ArrowUpRight className="float-right" size={20} />
                  {s}
                  <b>{n}</b>
                </button>
              ))}
            </div>
            <div className="split">
              <section>
                <h3>最近导入的文献</h3>
                {papers.slice(0, 5).map(paper)}
                {!papers.length && <small>等待论文导入</small>}
              </section>
              <section>
                <h3>图像速览</h3>
                {gallery(photos.slice(0, 6))}
                <button className="text" onClick={() => go(2)}>
                  查看图像库 →
                </button>
              </section>
            </div>
          </>
        )}
        {[1, 2].includes(page) && (
          <section>
            <h3>{page === 1 ? "文献检索" : "以文搜图"}</h3>
            {form}
            <small>点击标题阅读原文 · 输入自然语言检索</small>
            {page === 1 ? (res || papers).map(paper) : gallery(res || photos)}
            {res?.length === 0 && <p>未找到结果，请检查索引或更换关键词。</p>}
          </section>
        )}
        {page === 2 && preview && (
          <div className="light" onClick={() => V("")}>
            <img src={preview} />
            <X />
          </div>
        )}
        {page === 3 && (
          <div className={preview ? "split" : ""}>
            {preview && <iframe src={preview} />}
            <section>
              <h3>带引用的文献问答</h3>
              <select
                value={scope}
                onChange={(e) => {
                  F(e.target.value);
                  V(e.target.value ? link(e.target.value) : "");
                }}
              >
                <option value="">全部论文</option>
                {papers.map((r) => (
                  <option key={r.path} value={r.path}>
                    {r.title}
                  </option>
                ))}
              </select>
              {form}
              {scope && (
                <div className="tabs">
                  {["总结这篇论文", "生成结构化阅读笔记"].map((t) => (
                    <button key={t} onClick={() => Q(t)}>
                      {t}
                    </button>
                  ))}
                </div>
              )}
              {!data.api && (
                <button className="text" onClick={() => go(6)}>
                  在系统设置中配置 DeepSeek →
                </button>
              )}
              <p className="whitespace-pre-wrap">{res?.answer}</p>
              {res?.refs?.map((r, i) => (
                <button
                  className="paper"
                  key={i}
                  onClick={() => V(link(r.path) + "#page=" + r.page)}
                >
                  [{i + 1}] {r.title} · p.{r.page}
                </button>
              ))}
            </section>
          </div>
        )}
        {page === 4 && (
          <section>
            <h3>按主题归档</h3>
            <select value={scope} onChange={(e) => F(e.target.value)}>
              <option value="">整个文献库</option>
              <option value="data/inbox">待整理的上传文件</option>
              {papers.map((r) => (
                <option key={r.path} value={r.path}>
                  {r.title}
                </option>
              ))}
            </select>
            <input
              className="box"
              value={topics}
              onChange={(e) => U(e.target.value)}
            />
            <div className="tabs">
              <button
                disabled={busy}
                onClick={() => run(() => post("organize", topics, scope, true))}
              >
                预览分类
              </button>
              <button
                disabled={busy}
                className="primary"
                onClick={() =>
                  run(() => post("organize", topics, scope, false))
                }
              >
                开始整理
              </button>
              <button
                disabled={busy}
                onClick={() =>
                  run(async () => {
                    await post("undo");
                    return null;
                  })
                }
              >
                <Undo size={15} />
                撤销上次移动
              </button>
            </div>
            {res?.map((r) => (
              <div className="paper" key={r.src}>
                {r.src} → {r.dst}
                <small>{r.reason}</small>
              </div>
            ))}
          </section>
        )}
        {page === 5 && (
          <section>
            <h3>实验结果</h3>
            {Object.entries(data.report || {}).map(([k, v]: any) => (
              <div key={k}>
                <b>{k}</b>
                {Object.entries(v).map(([m, a]: any) => (
                  <div key={m} className="bar">
                    {m} · {String(a)}
                    <div
                      style={{
                        width:
                          Math.min(
                            100,
                            Number(a) *
                              (m.includes("ms") || m.endsWith(" s") ? 1 : 100),
                          ) + "%",
                      }}
                    />
                  </div>
                ))}
              </div>
            ))}
            {!Object.keys(data.report || {}).length && (
              <p>评测完成后展示真实结果。</p>
            )}
            <h3>分类分布</h3>
            {groups.map(([n, v]: any) => (
              <div className="bar" key={n}>
                {n} · {v}
                <div style={{ width: (100 * v) / papers.length + "%" }} />
              </div>
            ))}
          </section>
        )}
        {page === 6 && (
          <section>
            <h3>DeepSeek API</h3>
            <small>
              密钥仅保留在服务进程内。启用后，问题和相关论文片段会发送给
              DeepSeek。
            </small>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const key = q;
                Q("");
                run(() => post("key", key));
              }}
            >
              <input
                type="password"
                autoComplete="off"
                value={q}
                placeholder="输入密钥，留空提交可清除"
                onChange={(e) => Q(e.target.value)}
              />
              <button className="primary">应用</button>
            </form>
            <button className="text" onClick={() => run(() => post("test"))}>
              测试连接
            </button>
            {typeof res === "string" && <b> · {res}</b>}
            <p>已用 Token · {data.usage}</p>
            <h3>数据与索引</h3>
            <p>
              原始论文 {data.raw} / 50 · {data.text} / {data.vision}
            </p>
            <button
              className="primary"
              disabled={busy}
              onClick={() => run(() => post("index"))}
            >
              增量更新索引
            </button>
            {Array.isArray(res) && <pre>{JSON.stringify(res, null, 2)}</pre>}
          </section>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
