// 사주 서비스 챗봇 · 답변 중계 서버 (Cloudflare Worker)
// 방문자는 API 키 없이 이 서버로 질문을 보내고, 서버가 숨겨 둔 Gemini 키로 대신 호출합니다.
// 키는 `npx wrangler secret put GEMINI_API_KEY`로 넣고, 코드나 저장소에는 절대 적지 않습니다.

const UPSTREAM = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
const MAX_BODY_CHARS = 16000;   // 프롬프트 + 청크 4개면 충분한 크기
const MAX_TOKENS = 800;         // 답변 길이 상한

function allowedOrigin(origin, env) {
  const list = (env.ALLOWED_ORIGINS || "").split(",").map((s) => s.trim()).filter(Boolean);
  return list.includes(origin) ? origin : null;
}

function cors(origin) {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function json(status, body, origin) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...(origin ? cors(origin) : {}) },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = allowedOrigin(request.headers.get("Origin") || "", env);

    if (request.method === "OPTIONS") {
      return origin ? new Response(null, { status: 204, headers: cors(origin) }) : new Response(null, { status: 403 });
    }
    if (url.pathname === "/" && request.method === "GET") {
      return json(200, { ok: true, service: "saju-chatbot-proxy", model: env.MODEL }, origin);
    }
    if (url.pathname !== "/v1/chat/completions" || request.method !== "POST") {
      return json(404, { error: { message: "없는 경로예요" } }, origin);
    }
    // 챗봇 배포 주소에서 온 요청만 받아요.
    if (!origin) return json(403, { error: { message: "허용되지 않은 출처예요" } }, null);

    // 방문자 한 명이 짧은 시간에 너무 많이 보내지 못하게 막아요 (분당 20회).
    if (env.LIMITER) {
      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const { success } = await env.LIMITER.limit({ key: ip });
      if (!success) return json(429, { error: { message: "요청이 너무 많아요. 잠시 후 다시 시도해 주세요." } }, origin);
    }

    if (!env.GEMINI_API_KEY) return json(500, { error: { message: "서버에 API 키가 설정되지 않았어요" } }, origin);

    const raw = await request.text();
    if (raw.length > MAX_BODY_CHARS) return json(413, { error: { message: "질문이 너무 길어요" } }, origin);
    let body;
    try { body = JSON.parse(raw); } catch { return json(400, { error: { message: "요청 형식이 잘못됐어요" } }, origin); }
    if (!Array.isArray(body.messages) || body.messages.length > 6) {
      return json(400, { error: { message: "요청 형식이 잘못됐어요" } }, origin);
    }

    // 모델과 길이는 서버가 정해요. 방문자가 비싼 모델로 바꾸지 못하게 합니다.
    const upstreamBody = {
      model: env.MODEL,
      messages: body.messages.map((m) => ({ role: m.role, content: String(m.content ?? "") })),
      stream: Boolean(body.stream),
      temperature: typeof body.temperature === "number" ? body.temperature : 0.2,
      max_tokens: MAX_TOKENS,
    };

    const res = await fetch(UPSTREAM, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GEMINI_API_KEY}` },
      body: JSON.stringify(upstreamBody),
    });

    // 스트리밍 응답을 그대로 흘려보내요.
    const headers = new Headers(cors(origin));
    headers.set("Content-Type", res.headers.get("Content-Type") || "application/json");
    headers.set("Cache-Control", "no-store");
    return new Response(res.body, { status: res.status, headers });
  },
};
