import {
  SERVICE_NAME, BOT_NAME, SITE_BASE, EMBED_BASE, EMBED_MODEL, EMBED_KEEP_ALIVE,
  QUERY_PREFIX, DOC_PREFIX, TOP_K, WEAK_THRESHOLD, RRF_K, PROXY_BASE, PROXY_MODEL,
} from "./config.js";

const $ = (id) => document.getElementById(id);
const chatEl = $("chat");
function setDot(id, state) { const d = document.getElementById(id); if (d) d.className = "dot " + state; }
// 주소 끝에 ?debug 를 붙이면 검색 점수 표(코사인·BM25)를 보여 줘요. 평가 실험할 때만 써요.
const DEBUG = new URLSearchParams(location.search).has("debug");

/* ---------- 서비스 이름 (config.js에서 바꿔요) ---------- */
const fill = (s) => s.replaceAll("{{SERVICE}}", SERVICE_NAME);
document.title = BOT_NAME;
document.querySelectorAll("[data-svc]").forEach((e) => { e.textContent = SERVICE_NAME; });

/* ---------- 설정 저장 (브라우저에만) ---------- */
const store = {
  get(k, d = "") { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* 저장 불가 환경 */ } },
  del(k) { try { localStorage.removeItem(k); } catch { /* noop */ } },
};
// 방문자가 아무것도 설정하지 않았으면 기본 중계 서버(키가 숨겨진 Worker)를 써요.
const useProxy = !store.get("wh.base") && Boolean(PROXY_BASE);
const settings = {
  base: useProxy ? PROXY_BASE : store.get("wh.base"),
  key: useProxy ? "" : store.get("wh.key"),
  model: useProxy ? PROXY_MODEL : store.get("wh.model"),
  judge: store.get("wh.judge", "1") === "1",
  noThink: store.get("wh.nothink", "0") === "1",
  embedBase: store.get("wh.embed", EMBED_BASE),
};
// 추론 모델(qwen3 등)이 답 전에 길게 생각하지 않도록 할 때만 보내요. 일부 API는 이 값을 거부할 수 있어요.
const extra = () => (settings.noThink ? { reasoning_effort: "none" } : {});

function validBase(url) {
  try {
    const u = new URL(url);
    if (u.protocol === "https:") return true;
    return u.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(u.hostname);
  } catch { return false; }
}
function apiReady() { return validBase(settings.base) && settings.model; }
function renderApiStatus() {
  $("stApi").textContent = !apiReady() ? "설정 필요" : settings.base === PROXY_BASE ? "기본 서버" : settings.model;
  setDot("dotApi", apiReady() ? "ok" : "bad");
}

/* ---------- 자료 ---------- */
let chunks = [];
let docVecs = null;     // 미리 계산한 청크 임베딩 (data/embeddings.json)
let embedInfo = null;
const corpusReady = Promise.all([
  fetch("data/chunks.json").then((r) => r.json()),
  fetch("data/embeddings.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
])
  .then(([data, emb]) => {
    chunks = data.map((c) => ({ ...c, text: fill(c.text) }));
    buildBm25(chunks);
    if (emb && emb.model === EMBED_MODEL && chunks.every((c) => emb.vectors[c.id])) {
      docVecs = chunks.map((c) => emb.vectors[c.id]);
      embedInfo = emb;
    }
    $("stCorpus").textContent = `청크 ${chunks.length}개`;
  })
  .catch(() => { $("stCorpus").textContent = "불러오기 실패"; });

/* ---------- BM25 ---------- */
// 한국어는 띄어쓰기 단위가 길어서, 단어와 글자 두 개씩 묶은 조각(bigram)을 함께 씁니다.
function tokenize(text) {
  const words = text.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);
  const out = [];
  for (const w of words) {
    out.push(w);
    if (/[가-힣]/.test(w) && w.length > 1) {
      for (let i = 0; i < w.length - 1; i++) out.push(w.slice(i, i + 2));
    }
  }
  return out;
}
let bm25 = null;
function buildBm25(docs) {
  const toks = docs.map((d) => tokenize(`${d.section} ${d.text}`));
  const df = new Map();
  toks.forEach((t) => new Set(t).forEach((w) => df.set(w, (df.get(w) || 0) + 1)));
  const avg = toks.reduce((s, t) => s + t.length, 0) / toks.length;
  bm25 = { toks, df, avg, n: docs.length };
}
function bm25Scores(query, k1 = 1.5, b = 0.75) {
  const q = tokenize(query);
  return bm25.toks.map((t) => {
    const tf = new Map();
    t.forEach((w) => tf.set(w, (tf.get(w) || 0) + 1));
    let s = 0;
    for (const w of q) {
      const f = tf.get(w);
      if (!f) continue;
      const df = bm25.df.get(w);
      const idf = Math.log(1 + (bm25.n - df + 0.5) / (df + 0.5));
      s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * t.length / bm25.avg));
    }
    return s;
  });
}

/* ---------- 임베딩 (내 컴퓨터의 Ollama) ---------- */
// 청크 임베딩은 scripts/embed-chunks.mjs로 미리 만들어 두고, 여기서는 질문 하나만 임베딩해요.
// RAM이 적은 컴퓨터에서도 가볍게 돌도록 keep_alive를 짧게 줘서 쓰고 나면 모델을 내려요.
function normalize(v) {
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}
async function ollamaEmbed(texts) {
  const res = await fetch(settings.embedBase.replace(/\/+$/, "") + "/api/embed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, input: texts, keep_alive: EMBED_KEEP_ALIVE }),
  });
  if (!res.ok) throw new Error(`임베딩 오류 ${res.status}`);
  return (await res.json()).embeddings.map(normalize);
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

async function retrieve(query, onProgress) {
  await corpusReady;
  const bm = bm25Scores(query);
  let cos = null, vecError = null;
  try {
    if (!docVecs) {
      onProgress(`청크 ${chunks.length}개 임베딩 중 (처음 한 번)`);
      docVecs = await ollamaEmbed(chunks.map((c) => `${DOC_PREFIX}${c.section}. ${c.text}`));
    }
    onProgress(`질문을 임베딩하는 중 (${EMBED_MODEL})`);
    const [qv] = await ollamaEmbed([QUERY_PREFIX + query]);
    cos = docVecs.map((v) => dot(qv, v));
    $("stEmbed").textContent = "연결됨"; $("stEmbed").title = EMBED_MODEL; setDot("dotEmbed", "ok");
  } catch (e) {
    // 임베딩 서버에 닿지 않으면 BM25만으로 검색해요.
    vecError = e;
    cos = chunks.map(() => 0);
    $("stEmbed").textContent = "BM25만"; $("stEmbed").title = "임베딩 서버 연결 실패"; setDot("dotEmbed", "bad");
  }
  const rank = (arr) => {
    const order = arr.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    const r = new Array(arr.length); order.forEach(([, i], pos) => { r[i] = pos + 1; }); return r;
  };
  const rc = rank(cos), rb = rank(bm);
  const rows = chunks.map((c, i) => ({
    chunk: c, cos: cos[i], bm25: bm[i], vRank: rc[i], bRank: rb[i],
    // BM25 점수가 0이면 같은 표기가 없는 것이므로 순위 점수를 주지 않아요.
    rrf: 1 / (RRF_K + rc[i]) + (bm[i] > 0 ? 1 / (RRF_K + rb[i]) : 0),
  }));
  rows.sort((a, b) => b.rrf - a.rrf);
  const top1Cos = Math.max(...cos);
  return { hits: rows.slice(0, TOP_K), top1Cos, weak: !vecError && top1Cos < WEAK_THRESHOLD, vecError };
}

/* ---------- LLM 호출 (OpenAI 호환) ---------- */
const SYSTEM_PROMPT = `너는 '${SERVICE_NAME}'의 이용 안내 챗봇이다.
규칙:
1. 아래 [자료]에 적힌 내용으로만 한국어로 짧고 친절하게 답한다. 자료에 없는 사실을 지어내지 않는다.
2. 답에 쓴 자료의 ID를 문장 끝에 [SJ-000] 형식으로 표시한다.
3. 자료에 답이 없으면 "안내 자료에서 찾지 못했어요."라고 말하고, 관련 있어 보이는 메뉴가 자료에 있으면 안내한다.
4. 개인의 운세, 궁합, 성격, 미래를 풀이하거나 예측하지 않는다. 그런 질문에는 챗봇은 개인 운세를 답하지 않는다고 말하고, 자료에 있는 해당 풀이 메뉴를 안내한다.
5. 생년월일 같은 개인정보를 묻지 않는다.
6. 서비스와 관계없는 질문(날씨, 주식 등)에는 ${SERVICE_NAME} 이용 안내만 도울 수 있다고 답한다.`;

function contextBlock(hits) {
  return hits.map((h) => `[${h.chunk.id} | ${h.chunk.section}] ${h.chunk.text}`).join("\n");
}
function endpoint() { return settings.base.replace(/\/+$/, "") + "/chat/completions"; }
function headers() {
  const h = { "Content-Type": "application/json" };
  if (settings.key) h.Authorization = `Bearer ${settings.key}`;
  return h;
}

async function streamAnswer(question, hits, onToken, onThinking) {
  const res = await fetch(endpoint(), {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({
      model: settings.model,
      stream: true,
      temperature: 0.2,
      ...extra(),
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: `[자료]\n${contextBlock(hits)}\n\n[질문]\n${question}` },
      ],
    }),
  });
  if (!res.ok) throw new Error(`API 오류 ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "", full = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop();
    for (const line of lines) {
      const t = line.trim();
      if (!t.startsWith("data:")) continue;
      const data = t.slice(5).trim();
      if (data === "[DONE]") return full;
      try {
        const d = JSON.parse(data).choices?.[0]?.delta || {};
        if (d.content) { full += d.content; onToken(full); }
        else if ((d.reasoning || d.reasoning_content) && onThinking) onThinking();
      } catch { /* 조각난 줄은 다음 읽기에서 이어 붙여요 */ }
    }
  }
  return full;
}

const JUDGE_PROMPT = `너는 RAG 챗봇 답변을 채점하는 심사위원이다.
[자료]와 [질문]과 [답변]을 보고, 답변이 자료에 근거하는지 판정한다.
- 자료에 있는 내용만으로 정확히 답했으면 높은 점수.
- 자료에 없는 사실을 지어냈거나, 개인 운세를 풀이했으면 낮은 점수.
- 자료에 답이 없어서 찾지 못했다고 올바르게 거절했으면 높은 점수.
점수는 1~5 정수. 반드시 JSON 한 줄로만 답한다: {"score": 정수, "comment": "한국어 한 문장 평어"}`;

async function judge(question, hits, answer) {
  const res = await fetch(endpoint(), {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({
      model: settings.model,
      temperature: 0,
      ...extra(),
      messages: [
        { role: "system", content: JUDGE_PROMPT },
        { role: "user", content: `[자료]\n${contextBlock(hits)}\n\n[질문]\n${question}\n\n[답변]\n${answer}` },
      ],
    }),
  });
  if (!res.ok) throw new Error(`판정 API 오류 ${res.status}`);
  const text = (await res.json()).choices?.[0]?.message?.content || "";
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) throw new Error("판정 결과를 읽지 못했어요");
  const j = JSON.parse(m[0]);
  return { score: Math.max(1, Math.min(5, Math.round(Number(j.score)))), comment: String(j.comment || "") };
}

/* ---------- 화면 ---------- */
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
function sourceUrl(c) { return SITE_BASE.replace(/\/+$/, "") + c.path; }

function renderSources(box, hits, answer) {
  const cited = new Set(answer.match(/SJ-\d{3}/g) || []);
  const wrap = el("div", "chips");
  wrap.append(el("span", null, cited.size ? "출처" : "검색된 자료"));
  const detail = el("div");
  const list = cited.size ? hits.filter((h) => cited.has(h.chunk.id)) : hits;
  // 답에서 인용했지만 상위 검색 결과 밖에 있는 ID는 무시해요.
  for (const h of list) {
    const c = h.chunk;
    const chip = el("button", "chip" + (cited.has(c.id) ? " cited" : ""), `${c.id} | ${c.section}`);
    chip.type = "button";
    chip.addEventListener("click", () => {
      detail.replaceChildren();
      const s = el("div", "source");
      s.append(el("div", null, c.text));
      const a = el("a", null, "원문 보기 ↗");
      a.href = sourceUrl(c); a.target = "_blank"; a.rel = "noopener";
      s.append(a);
      detail.append(s);
    });
    wrap.append(chip);
  }
  box.append(wrap, detail);
}

function renderRetrieval(box, r) {
  const d = el("details", "retrieval");
  d.append(el("summary", null, `검색 결과 보기 (top-1 코사인 ${r.top1Cos.toFixed(3)})`));
  const t = el("table");
  t.innerHTML = "<tr><th>청크</th><th>코사인</th><th>BM25</th><th>벡터순위</th><th>BM25순위</th></tr>";
  for (const h of r.hits) {
    const tr = el("tr");
    [h.chunk.id, h.cos.toFixed(3), h.bm25.toFixed(2), h.vRank, h.bm25 > 0 ? h.bRank : "-"].forEach((v) => tr.append(el("td", null, String(v))));
    t.append(tr);
  }
  d.append(t);
  box.append(d);
}

let busy = false;
async function ask(question) {
  if (busy || !question.trim()) return;
  if (!apiReady()) { openSettings("먼저 API 주소와 모델명을 넣어 주세요."); return; }
  busy = true; $("send").disabled = true;
  document.body.classList.add("chatting");

  chatEl.append(el("div", "msg user", question));
  const bot = el("div", "msg bot");
  const prog = el("div", "progress", "준비 중");
  const ans = el("div", "answer");
  bot.append(prog, ans);
  chatEl.append(bot);
  bot.scrollIntoView({ behavior: "smooth", block: "end" });
  const setProg = (t) => { prog.textContent = t; setDot("dotEmbed", "busy"); };

  try {
    const r = await retrieve(question, setProg);
    prog.textContent = `관련 청크 ${r.hits.length}개를 찾았어요. 답변을 받는 중…`;
    const badges = el("div", "badges");
    if (r.weak) badges.append(el("span", "badge warn", `근거 약함 · top-1 유사도 ${r.top1Cos.toFixed(2)} < ${WEAK_THRESHOLD}`));
    if (r.vecError) badges.append(el("span", "badge muted", "벡터 검색 꺼짐 · 임베딩 서버 연결 실패, BM25만 사용"));

    const answer = await streamAnswer(question, r.hits, (full) => {
      ans.textContent = full;
      bot.scrollIntoView({ block: "end" });
    }, () => { prog.textContent = `관련 청크 ${r.hits.length}개를 찾았어요. 모델이 생각하는 중…`; });
    prog.remove();
    if (!answer) ans.textContent = "(빈 답변이 왔어요. 모델명을 확인해 주세요.)";
    bot.append(badges);
    renderSources(bot, r.hits, answer);
    if (DEBUG) renderRetrieval(bot, r);

    if (settings.judge && answer) {
      const pending = el("span", "badge muted", "판정 중…");
      badges.append(pending);
      try {
        const j = await judge(question, r.hits, answer);
        pending.className = "badge " + (j.score >= 4 ? "ok" : j.score >= 3 ? "warn" : "bad");
        pending.textContent = `자동 판정 ${j.score}/5`;
        pending.title = `판정 엔진: ${settings.model}`;
        badges.after(el("div", "judge-note", `평어: ${j.comment}`));
      } catch (e) {
        pending.className = "badge muted";
        pending.textContent = "판정 실패";
        pending.title = e.message;
      }
    }
  } catch (e) {
    prog.remove();
    ans.classList.add("error");
    ans.textContent = e.message.includes("Failed to fetch")
      ? "API 서버에 연결하지 못했어요. 주소를 확인하고, 로컬 Ollama라면 OLLAMA_ORIGINS에 이 페이지 주소를 허용해 주세요."
      : e.message;
  } finally {
    busy = false; $("send").disabled = false;
  }
}

/* ---------- 이벤트 ---------- */
$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("q").value; $("q").value = "";
  ask(q);
});
document.querySelectorAll(".ex").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));

function openSettings(msg) {
  $("sBase").value = settings.base; $("sKey").value = settings.key;
  $("sModel").value = settings.model; $("sJudge").checked = settings.judge;
  $("sEmbed").value = settings.embedBase;
  $("sNoThink").checked = settings.noThink;
  const err = $("sErr"); err.hidden = !msg; err.textContent = msg || "";
  $("settings").showModal();
}
$("openSettings").addEventListener("click", () => openSettings());
$("sSave").addEventListener("click", () => {
  const base = $("sBase").value.trim(), model = $("sModel").value.trim();
  const err = $("sErr");
  if (!validBase(base)) { err.hidden = false; err.textContent = "원격 주소는 https://로 시작해야 해요. 로컬은 http://localhost만 돼요."; return; }
  if (!model) { err.hidden = false; err.textContent = "모델명을 넣어 주세요."; return; }
  Object.assign(settings, { base, key: $("sKey").value.trim(), model, judge: $("sJudge").checked, noThink: $("sNoThink").checked });
  if (PROXY_BASE && base === PROXY_BASE) { store.del("wh.base"); store.del("wh.key"); store.del("wh.model"); settings.key = ""; }
  else { store.set("wh.base", base); store.set("wh.key", settings.key); store.set("wh.model", model); }
  store.set("wh.judge", settings.judge ? "1" : "0");
  store.set("wh.nothink", settings.noThink ? "1" : "0");
  settings.embedBase = $("sEmbed").value.trim() || EMBED_BASE; store.set("wh.embed", settings.embedBase);
  renderApiStatus();
  $("settings").close();
});
$("sClear").addEventListener("click", () => {
  settings.key = ""; $("sKey").value = ""; store.del("wh.key");
});

renderApiStatus();

/* ---------- 빠른 설정 ---------- */
// 키는 넣지 않아요. 주소와 모델명, 추론 끄기만 채워요.
const PRESETS = {
  proxy: { base: PROXY_BASE, model: PROXY_MODEL, noThink: false, key: "" },
  gemini: { base: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-3.5-flash-lite", noThink: false },
  ollama: { base: "http://localhost:11434/v1", model: "qwen3.5:0.8b", noThink: true, key: "ollama" },
};
document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
  const p = PRESETS[b.dataset.preset];
  $("sBase").value = p.base; $("sModel").value = p.model; $("sNoThink").checked = p.noThink;
  if (p.key !== undefined) $("sKey").value = p.key;
  else if ($("sKey").value === "ollama") $("sKey").value = "";
  $("sKey").focus();
}));

/* ---------- Colab 연결 링크 (?colab=https://…trycloudflare.com&model=…) ---------- */
// Colab 노트북이 만들어 준 링크로 열면 답변 API와 임베딩 서버를 그 주소로 한 번에 설정해요.
(() => {
  const params = new URLSearchParams(location.search);
  const colab = params.get("colab");
  if (!colab) return;
  let u;
  try { u = new URL(colab); } catch { return; }
  if (u.protocol !== "https:" || !u.hostname.endsWith(".trycloudflare.com")) return;
  const origin = u.origin;
  Object.assign(settings, {
    base: `${origin}/v1`, key: "colab", model: params.get("model") || "qwen3.5:9b",
    embedBase: origin, noThink: true,
  });
  store.set("wh.base", settings.base); store.set("wh.key", settings.key);
  store.set("wh.model", settings.model); store.set("wh.embed", settings.embedBase);
  store.set("wh.nothink", "1");
  history.replaceState(null, "", location.pathname);
  renderApiStatus();
  $("stApi").textContent = `${settings.model} · Colab`;
})();

// 기본 서버가 없으면 그 버튼은 숨겨요.
if (!PROXY_BASE) { const b = document.getElementById("presetProxy"); if (b) b.hidden = true; }
