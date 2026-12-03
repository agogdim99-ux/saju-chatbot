# 월하당 이용 안내 챗봇 (실습용)

월하당 공개 페이지 내용으로만 답하고, 답변마다 출처를 보여 주는 RAG 안내 챗봇입니다.

- 기획: [PRD.md](PRD.md)
- 자료: [data/chunks.json](data/chunks.json) (월하당 페이지 5곳, 청크 14개)
- 설정: [config.js](config.js) — 월하당을 배포하면 `SITE_BASE`를 실제 주소로 바꾸세요.

## 동작
1. 질문을 브라우저에서 `onnx-community/embeddinggemma-300m-ONNX`로 임베딩합니다. 모델은 첫 질문 때 내려받습니다.
2. 코사인 유사도와 BM25 순위를 RRF로 합쳐 상위 4개 청크를 고릅니다. top-1 코사인이 0.55보다 낮으면 '근거 약함' 배지를 띄웁니다.
3. 청크를 `[ID | section] 본문` 형식으로 프롬프트에 넣고, OpenAI 호환 API로 답을 스트리밍합니다.
4. 같은 API로 한 번 더 호출해 자동 판정 점수(1~5)와 평어를 배지로 보여 줍니다.

## API 연결
오른쪽 위 **API 설정**에 OpenAI 호환 주소, 키, 모델명을 넣습니다.
- 원격 주소는 `https://`여야 합니다.
- 로컬 Ollama는 `http://localhost:11434/v1`과 아무 키나 넣고, `OLLAMA_ORIGINS`에 이 Pages 주소를 허용하세요.

> 키는 브라우저 localStorage에만 저장됩니다. 상용 서비스에 붙일 때는 키를 숨기는 서버 중계가 필요합니다.
