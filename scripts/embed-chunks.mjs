// 청크 임베딩을 미리 계산해 data/embeddings.json에 저장합니다.
// 브라우저는 질문 하나만 임베딩하면 되므로, RAM이 적은 컴퓨터에서도 가볍게 돌아갑니다.
// 사용법: node scripts/embed-chunks.mjs            (청크 임베딩 저장)
//        node scripts/embed-chunks.mjs --check    (예시 질문의 top-1 유사도 확인)
import { readFile, writeFile } from "node:fs/promises";
import {
  SERVICE_NAME, EMBED_BASE, EMBED_MODEL, QUERY_PREFIX, DOC_PREFIX,
} from "../config.js";

const fill = (s) => s.replaceAll("{{SERVICE}}", SERVICE_NAME);
const chunks = JSON.parse(await readFile(new URL("../data/chunks.json", import.meta.url), "utf8"));

async function embed(texts) {
  const res = await fetch(`${EMBED_BASE}/api/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, input: texts, keep_alive: "30s" }),
  });
  if (!res.ok) throw new Error(`Ollama 임베딩 오류 ${res.status}: ${await res.text()}`);
  return (await res.json()).embeddings;
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (v) => { const n = Math.sqrt(dot(v, v)) || 1; return v.map((x) => x / n); };

const docTexts = chunks.map((c) => `${DOC_PREFIX}${c.section}. ${fill(c.text)}`);
const vecs = (await embed(docTexts)).map(norm);

if (process.argv.includes("--check")) {
  const qs = [
    "출생시간 모르면 어떻게 돼?", "오행 그래프가 높으면 좋은 거야?", "결제해야 돼?",
    "내 기록은 어디 저장돼?", "일간이 뭐야?",
    "내 내년 연애운 어때?", "내일 날씨 어때?", "강남 아파트 지금 사도 돼?",
  ];
  const qv = (await embed(qs.map((q) => QUERY_PREFIX + q))).map(norm);
  qs.forEach((q, i) => {
    const scored = vecs.map((v, j) => [dot(qv[i], v), chunks[j].id]).sort((a, b) => b[0] - a[0]);
    console.log(`${scored[0][0].toFixed(3)}  ${scored[0][1]}  ${q}`);
  });
} else {
  const out = {
    model: EMBED_MODEL,
    service: SERVICE_NAME,
    dims: vecs[0].length,
    vectors: Object.fromEntries(chunks.map((c, i) => [c.id, vecs[i].map((x) => +x.toFixed(6))])),
  };
  await writeFile(new URL("../data/embeddings.json", import.meta.url), JSON.stringify(out));
  console.log(`청크 ${chunks.length}개, ${out.dims}차원 임베딩을 저장했어요 (${EMBED_MODEL}).`);
}
