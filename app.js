import {
  SITE_BASE, EMBED_MODEL, EMBED_DTYPE, QUERY_PREFIX, DOC_PREFIX,
  TOP_K, WEAK_THRESHOLD, RRF_K,
} from "./config.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const $ = (id) => document.getElementById(id);
const chatEl = $("chat");

/* ---------- 설정 저장 (브라우저에만) ---------- */
const store = {
  get(k, d = "") { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* 저장 불가 환경 */ } },
  del(k) { try { localStorage.removeItem(k); } catch { /* noop */ } },
};
const settings = {
  base: store.get("wh.base"),
  key: store.get("wh.key"),
  model: store.get("wh.model"),
  judge: store.get("wh.judge", "1") === "1",
  noThink: store.get("wh.nothink", "0") === "1",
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
  $("stApi").textContent = apiReady() ? `${settings.model} 연결됨` : "설정 필요 (오른쪽 위 API 설정)";
}

/* ---------- 자료 ---------- */
let chunks = [];
const corpusReady = fetch("data/chunks.json")
  .then((r) => r.json())
  .then((data) => {
    chunks = data;
    buildBm25(chunks);
    $("stCorpus").textContent = `월하당 페이지 청크 ${chunks.length}개`;
  })
  .catch(() => { $("stCorpus").textContent = "자료를 불러오지 못했어요"; });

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

/* ---------- 임베딩 (브라우저) ---------- */
let embedder = null;
let docVecs = null;
function normalize(v) {
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}
async function loadEmbedder(onProgress) {
  if (embedder) return embedder;
  const { AutoModel, AutoTokenizer, env } = await import(TRANSFORMERS_URL);
  env.allowLocalModels = false;
  const files = new Map();
  const progress_callback = (p) => {
    if (p.status === "progress" && p.total) {
      files.set(p.file, [p.loaded, p.total]);
      let l = 0, t = 0; files.forEach(([a, b]) => { l += a; t += b; });
      onProgress(`임베딩 모델 내려받는 중 ${Math.round((l / t) * 100)}% (${(t / 1e6).toFixed(0)}MB)`);
    }
  };
  const tokenizer = await AutoTokenizer.from_pretrained(EMBED_MODEL, { progress_callback });
  const model = await AutoModel.from_pretrained(EMBED_MODEL, { dtype: EMBED_DTYPE, progress_callback });
  embedder = async (texts) => {
    const inputs = await tokenizer(texts, { padding: true, truncation: true });
    const { sentence_embedding } = await model(inputs);
    return sentence_embedding.tolist().map(normalize);
  };
  return embedder;
}
async function ensureDocVecs(onProgress) {
  await corpusReady;
  const embed = await loadEmbedder(onProgress);
  if (!docVecs) {
    onProgress(`청크 ${chunks.length}개 임베딩 중`);
    docVecs = await embed(chunks.map((c) => `${DOC_PREFIX}${c.section}. ${c.text}`));
  }
  return embed;
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

async function retrieve(query, onProgress) {
  const embed = await ensureDocVecs(onProgress);
  $("stEmbed").textContent = "준비됨 (브라우저에서 실행)";
  onProgress("질문을 임베딩하고 검색하는 중");
  const [qv] = await embed([QUERY_PREFIX + query]);
  const cos = docVecs.map((v) => dot(qv, v));
  const bm = bm25Scores(query);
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
  return { hits: rows.slice(0, TOP_K), top1Cos, weak: top1Cos < WEAK_THRESHOLD };
}

/* ---------- LLM 호출 (OpenAI 호환) ---------- */
const SYSTEM_PROMPT = `너는 사주 서비스 '월하당'의 이용 안내 챗봇이다.
규칙:
1. 아래 [자료]에 적힌 내용으로만 한국어로 짧고 친절하게 답한다. 자료에 없는 사실을 지어내지 않는다.
2. 답에 쓴 자료의 ID를 문장 끝에 [WH-000] 형식으로 표시한다.
3. 자료에 답이 없으면 "월하당 안내 자료에서 찾지 못했어요."라고 말하고, 관련 있어 보이는 메뉴가 자료에 있으면 안내한다.
4. 개인의 운세, 궁합, 성격, 미래를 풀이하거나 예측하지 않는다. 그런 질문에는 챗봇은 개인 운세를 답하지 않는다고 말하고, 자료에 있는 해당 풀이 메뉴를 안내한다.
5. 생년월일 같은 개인정보를 묻지 않는다.
6. 월하당과 관계없는 질문(날씨, 주식 등)에는 월하당 이용 안내만 도울 수 있다고 답한다.`;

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
  const cited = new Set(answer.match(/WH-\d{3}/g) || []);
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

  chatEl.append(el("div", "msg user", question));
  const bot = el("div", "msg bot");
  const prog = el("div", "progress", "준비 중");
  const ans = el("div", "answer");
  bot.append(prog, ans);
  chatEl.append(bot);
  bot.scrollIntoView({ behavior: "smooth", block: "end" });
  const setProg = (t) => { prog.textContent = t; $("stEmbed").textContent = t; };

  try {
    const r = await retrieve(question, setProg);
    prog.textContent = `관련 청크 ${r.hits.length}개를 찾았어요. 답변을 받는 중…`;
    const badges = el("div", "badges");
    if (r.weak) badges.append(el("span", "badge warn", `근거 약함 · top-1 유사도 ${r.top1Cos.toFixed(2)} < ${WEAK_THRESHOLD}`));

    const answer = await streamAnswer(question, r.hits, (full) => {
      ans.textContent = full;
      bot.scrollIntoView({ block: "end" });
    }, () => { prog.textContent = `관련 청크 ${r.hits.length}개를 찾았어요. 모델이 생각하는 중…`; });
    prog.remove();
    if (!answer) ans.textContent = "(빈 답변이 왔어요. 모델명을 확인해 주세요.)";
    bot.append(badges);
    renderSources(bot, r.hits, answer);
    renderRetrieval(bot, r);

    if (settings.judge && answer) {
      const pending = el("span", "badge muted", "판정 중…");
      badges.append(pending);
      try {
        const j = await judge(question, r.hits, answer);
        pending.className = "badge " + (j.score >= 4 ? "ok" : j.score >= 3 ? "warn" : "bad");
        pending.textContent = `자동 판정 ${j.score}/5 · ${settings.model}`;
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
  store.set("wh.base", base); store.set("wh.key", settings.key); store.set("wh.model", model);
  store.set("wh.judge", settings.judge ? "1" : "0");
  store.set("wh.nothink", settings.noThink ? "1" : "0");
  renderApiStatus();
  $("settings").close();
});
$("sClear").addEventListener("click", () => {
  settings.key = ""; $("sKey").value = ""; store.del("wh.key");
});

renderApiStatus();
