# 사주 서비스 챗봇 (가칭 · 실습용)

사주 서비스의 공개 페이지 내용으로만 답하고, 답변마다 출처를 보여 주는 RAG 안내 챗봇입니다.

- 기획: [PRD.md](PRD.md)
- 자료: [data/chunks.json](data/chunks.json) (서비스 페이지 5곳, 청크 14개)
- 설정: [config.js](config.js)
  - `SERVICE_NAME`: 서비스 이름. 바꾸면 화면, 프롬프트, 청크에 모두 반영됩니다.
  - `SITE_BASE`: 서비스 본 사이트 주소. 출처 칩의 '원문 보기'가 이 주소로 열립니다.

## 동작
1. 질문을 내 컴퓨터의 Ollama `embeddinggemma-2:270m`으로 임베딩합니다. 청크 임베딩은 미리 계산해 `data/embeddings.json`에 들어 있습니다.
2. 코사인 유사도와 BM25 순위를 RRF로 합쳐 상위 4개 청크를 고릅니다. top-1 코사인이 0.68보다 낮으면 '근거 약함' 배지를 띄웁니다. 임베딩 서버에 연결하지 못하면 BM25만으로 검색합니다.
3. 청크를 `[ID | section] 본문` 형식으로 프롬프트에 넣고, OpenAI 호환 API로 답을 스트리밍합니다.
4. 같은 API로 한 번 더 호출해 자동 판정 점수(1~5)와 평어를 배지로 보여 줍니다.

## 준비 (RAM 8GB 기준)
```
ollama pull embeddinggemma-2:270m
ollama pull qwen3.5:0.8b
```
- 기본 태그 `embeddinggemma-2`(latest)는 1.3GB라 RAM 8GB에서는 270m을 씁니다.
- 배포 주소에서 쓰려면 Ollama가 이 Pages 출처를 허용해야 합니다: `OLLAMA_ORIGINS=https://<계정>.github.io`
- 앱의 **API 설정**에서 주소 `http://localhost:11434/v1`, 키는 아무 값, 모델 `qwen3.5:0.8b`를 넣고 **추론(생각) 끄기**를 켭니다.

## 자료나 이름을 바꾼 뒤
```
node scripts/embed-chunks.mjs           # 청크 임베딩 다시 만들기
node scripts/embed-chunks.mjs --check   # 예시 질문의 top-1 유사도 확인 (기준값 조정용)
```

> API 키는 브라우저 localStorage에만 저장됩니다. 상용 서비스에 붙일 때는 키를 숨기는 서버 중계가 필요합니다.

## Colab GPU로 돌리기 (RAM이 부족할 때)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agogdim99-ux/saju-chatbot/blob/main/colab/ollama_server.ipynb)

Colab 무료 T4 GPU에서 Ollama(`qwen3.5:9b` + `embeddinggemma-2:270m`)를 켜고 Cloudflare 임시 터널로 `https://` 주소를 만듭니다. 노트북 마지막 셀이 주는 링크를 열면 챗봇 설정이 자동으로 들어갑니다. 노트북은 `python scripts/make-colab.py`로 다시 만들 수 있습니다.
