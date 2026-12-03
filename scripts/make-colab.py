# colab/ollama_server.ipynb 를 만드는 스크립트입니다. (노트북 JSON을 손으로 쓰지 않으려고 둡니다)
# 사용법: python scripts/make-colab.py
import json, pathlib

APP_URL = "https://agogdim99-ux.github.io/saju-chatbot/"
ORIGIN = "https://agogdim99-ux.github.io"
CHAT_MODEL = "qwen3.5:9b"
EMBED_MODEL = "embeddinggemma-2:270m"

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}

cells = [
    md(f"""
# 사주 서비스 챗봇 · Colab GPU 서버

내 컴퓨터(RAM 8GB) 대신 **Colab 무료 GPU**에서 Ollama를 돌리고, 챗봇이 그 서버를 쓰게 합니다.

- 답변 모델: `{CHAT_MODEL}` (내 컴퓨터의 0.8B보다 훨씬 큰 모델)
- 검색 모델: `{EMBED_MODEL}` (챗봇에 미리 저장된 청크 임베딩과 같은 모델)
- API 키는 필요 없습니다.

**순서**: 위에서부터 ▶ 버튼을 하나씩 누르세요. 마지막 셀이 챗봇 연결 링크를 보여 줍니다.

> 이 탭을 닫거나 오래 쉬면 Colab 연결이 끊겨요. 다시 쓰려면 처음부터 다시 실행하세요. 연결 주소도 매번 바뀝니다.
"""),
    md("""
## 1. GPU가 켜져 있는지 확인
아래 셀을 실행했을 때 `Tesla T4` 같은 이름이 보이면 됩니다.
오류가 나면 메뉴에서 **런타임 → 런타임 유형 변경 → T4 GPU**를 고르고 저장한 뒤 다시 실행하세요.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## 2. Ollama 설치 (1~2분)"),
    code("""
!apt-get -qq update > /dev/null && apt-get -qq install -y zstd pciutils > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh
"""),
    md("""
## 3. Ollama 서버 켜기
챗봇 배포 주소에서 오는 요청만 허용합니다.
"""),
    code(f"""
import os, subprocess, time, urllib.request

env = dict(os.environ,
           OLLAMA_HOST="0.0.0.0:11434",
           OLLAMA_ORIGINS="{ORIGIN}",
           OLLAMA_KEEP_ALIVE="-1")
subprocess.Popen(["ollama", "serve"], env=env,
                 stdout=open("ollama.log", "w"), stderr=subprocess.STDOUT)

for _ in range(30):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434")
        print("✅ Ollama 서버가 켜졌어요")
        break
    except Exception:
        time.sleep(1)
else:
    print("❌ 서버가 켜지지 않았어요. ollama.log 를 확인하세요")
"""),
    md("## 4. 모델 내려받기 (2~4분)"),
    code(f"""
!ollama pull {CHAT_MODEL}
!ollama pull {EMBED_MODEL}
!ollama list
"""),
    md("""
## 5. 인터넷 주소 만들고 챗봇 연결 링크 받기
Cloudflare 임시 터널로 `https://…trycloudflare.com` 주소를 만듭니다. 계정은 필요 없어요.
"""),
    code(f"""
import re, subprocess, time, urllib.parse

!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared

log = open("tunnel.log", "w")
subprocess.Popen(["./cloudflared", "tunnel", "--no-autoupdate",
                  "--url", "http://localhost:11434",
                  "--http-host-header", "localhost:11434"],
                 stdout=log, stderr=subprocess.STDOUT)

url = None
for _ in range(60):
    m = re.search(r"https://(?!api\\.)[a-z0-9-]+\\.trycloudflare\\.com", open("tunnel.log").read())
    if m:
        url = m.group(0)
        break
    time.sleep(1)

if url:
    link = "{APP_URL}?" + urllib.parse.urlencode({{"colab": url, "model": "{CHAT_MODEL}"}})
    print("✅ 터널 주소:", url)
    print()
    print("👉 아래 링크를 눌러 챗봇을 여세요. 설정이 자동으로 들어가요:")
    print(link)
else:
    print("❌ 터널 주소를 만들지 못했어요. 이 셀을 다시 실행해 보세요")
"""),
    md("""
## 6. (선택) 연결 확인
터널이 첫 연결 때 몇 초 걸릴 수 있어요. `✅`가 나오면 준비 완료입니다.
"""),
    code(f"""
import json, urllib.request
time.sleep(3)
req = urllib.request.Request(url + "/api/embed",
                             data=json.dumps({{"model": "{EMBED_MODEL}", "input": ["테스트"]}}).encode(),
                             headers={{"Content-Type": "application/json"}})
dims = len(json.load(urllib.request.urlopen(req, timeout=60))["embeddings"][0])
print(f"✅ 터널로 임베딩 성공 ({{dims}}차원)")
"""),
]

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"},
                 "accelerator": "GPU"},
    "cells": cells,
}
out = pathlib.Path(__file__).resolve().parent.parent / "colab" / "ollama_server.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", out)
