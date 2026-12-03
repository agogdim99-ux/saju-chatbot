// 사주 서비스 챗봇 설정
// ── 이름 ─────────────────────────────────────────────
// 서비스 이름이 정해지면 SERVICE_NAME만 바꾸세요. 화면, 프롬프트, 자료(청크)의 {{SERVICE}}가 모두 이 이름으로 바뀝니다.
// 바꾼 뒤에는 `node scripts/embed-chunks.mjs`로 임베딩을 다시 만들어 주세요.
export const SERVICE_NAME = "사주 서비스";
export const BOT_NAME = `${SERVICE_NAME} 챗봇`;

// 서비스 본 사이트를 배포하면 SITE_BASE를 실제 주소로 바꾸세요. 출처 칩의 '원문 보기'가 이 주소로 열립니다.
export const SITE_BASE = "http://localhost:3000";

// ── 검색 (Ollama 임베딩) ──────────────────────────────
// RAM 8GB 기준으로 가장 가벼운 텍스트 전용 270m(약 300MB)을 씁니다.
// 기본 태그(latest, 1.3GB)는 답변 모델과 함께 올리면 메모리가 부족할 수 있어요.
export const EMBED_BASE = "http://localhost:11434";
export const EMBED_MODEL = "embeddinggemma-2:270m";
export const EMBED_KEEP_ALIVE = "2m"; // 쓰지 않으면 2분 뒤 메모리에서 내려요

// EmbeddingGemma 계열 권장 프롬프트 형식
export const QUERY_PREFIX = "task: search result | query: ";
export const DOC_PREFIX = "title: none | text: ";

export const TOP_K = 4;            // 프롬프트에 넣을 청크 수
export const WEAK_THRESHOLD = 0.68; // top-1 코사인이 이보다 낮으면 "근거 약함". embeddinggemma-2:270m 측정값: 답할 질문 0.74~0.83, 주제 밖 0.61~0.63
export const RRF_K = 60;           // 벡터 순위와 BM25 순위를 합칠 때 쓰는 상수

// ── 기본 답변 서버 (키 없이 쓰는 중계 서버) ─────────────
// 방문자가 API 설정을 하지 않으면 이 서버로 답변을 받아요. Gemini 키는 서버(Cloudflare Worker) 안에만 있어요.
// worker/ 폴더를 배포한 뒤 그 주소 + "/v1"을 넣으세요. 비워 두면 방문자가 직접 API를 설정해야 해요.
export const PROXY_BASE = "";
export const PROXY_MODEL = "gemini-3.5-flash-lite"; // 표시용. 실제 모델은 worker/wrangler.toml의 MODEL이 정해요.
