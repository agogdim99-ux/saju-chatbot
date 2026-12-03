// 월하당 이용 안내 챗봇 설정
// 월하당 본 사이트를 배포하면 SITE_BASE만 실제 주소로 바꾸세요. 출처 칩의 '원문 보기'가 이 주소로 열립니다.
export const SITE_BASE = "http://localhost:3000";

export const EMBED_MODEL = "onnx-community/embeddinggemma-300m-ONNX";
export const EMBED_DTYPE = "q8";

// EmbeddingGemma 권장 프롬프트 형식
export const QUERY_PREFIX = "task: search result | query: ";
export const DOC_PREFIX = "title: none | text: ";

export const TOP_K = 4;            // 프롬프트에 넣을 청크 수
export const WEAK_THRESHOLD = 0.55; // top-1 벡터 코사인 유사도가 이보다 낮으면 '근거 약함'
export const RRF_K = 60;           // 벡터 순위와 BM25 순위를 합칠 때 쓰는 상수
