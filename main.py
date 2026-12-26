import asyncio
import json
import os
import sys
import time
from typing import Literal, Optional

# فرض ترميز UTF-8 على ويندوز لتجنب أخطاء ترميز ascii مع النصوص العربية
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from prompts import STAGE_PROMPTS
from safety import check_safety

# تحميل متغيرات البيئة من ملف .env محلياً (إن وجد) دون الإفشال على بيئات الإنتاج مثل Render
try:
    load_dotenv(encoding="utf-8", override=False)
except Exception:
    pass

APP_TITLE = "نُهى - المساعد التعليمي الذكي"
COPYRIGHT_NOTICE = (
    "جميع الحقوق محفوظة لأعمال علي عبد النبي لصيانة المعدات المكتبية "
    "والحلول البرمجية © 2026"
)

app = FastAPI(
    title=APP_TITLE,
    version="1.1.0",
    description=f"واجهة برمجية تعليمية تكيفية لمشروع نُهى — {COPYRIGHT_NOTICE}",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_gemini_client: Optional[genai.Client] = None


class ChatRequest(BaseModel):
    child_name: str = Field(default="صديقي", min_length=1, max_length=60)
    stage: Literal["buds", "explorers", "creators"] = Field(default="buds")
    message: str = Field(..., min_length=1, max_length=2000)
    age: Optional[int] = Field(default=None, ge=3, le=18)


class ChatResponse(BaseModel):
    reply: str
    stage: str
    model_used: str
    copyright: str = COPYRIGHT_NOTICE


def get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API") or "").strip()
        if not api_key:
            raise RuntimeError(
                "لم يتم ضبط مفتاح GEMINI_API_KEY في متغيرات البيئة. يرجى إضافته في إعدادات المنصة (Render Environment)."
            )
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def get_model_name() -> str:
    raw_model = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    cleaned = raw_model.removeprefix("models/").strip()
    return cleaned or "gemini-2.5-flash"


def _is_transient_overload(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        "503" in msg
        or "unavailable" in msg
        or "high demand" in msg
        or "overloaded" in msg
    )


def generate_with_retry(
    client: genai.Client,
    model: str,
    contents: str,
    config: Optional[types.GenerateContentConfig] = None,
    retries: int = 3,
):
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_error = exc
            if _is_transient_overload(exc) and attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("تعذر توليد رد من النموذج.")


def build_system_instruction(
    stage: str, child_name: str, age: Optional[int] = None
) -> str:
    base_prompt = STAGE_PROMPTS.get(stage, STAGE_PROMPTS["buds"])
    learner_details = f"\nمعلومات إضافية عن المتعلم: الاسم المنادى به هو «{child_name}»."
    if age is not None:
        learner_details += f" العمر التقريبي: {age} سنوات."
    learner_details += (
        "\nخاطبه باسمه بلطف وبطريقة مناسبة لمرحلته دون طلب أي بيانات شخصية إضافية."
        "\nكن موجزاً وواضحاً ومباشراً لتسهيل الفهم وسرعة القراءة."
    )
    return f"{base_prompt}\n{learner_details}"


def build_user_prompt(message: str, child_name: str) -> str:
    return f"رسالة من ({child_name}):\n{message}"


def build_generate_config(
    stage: str, system_instruction: str
) -> types.GenerateContentConfig:
    temperature = 0.6 if stage == "buds" else 0.7
    max_tokens = {"buds": 220, "explorers": 450, "creators": 750}.get(stage, 350)
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )


@app.get("/api/info")
async def api_info():
    return {
        "status": "ok",
        "service": APP_TITLE,
        "model": get_model_name(),
        "copyright": COPYRIGHT_NOTICE,
    }
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>نُهى - المساعد التعليمي الذكي</title>
    <style>
        :root { --primary: #6366f1; --bg-color: #f8fafc; --card-bg: #ffffff; --text-main: #1e293b; --border: #e2e8f0; }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Tahoma, sans-serif; }
        body { background-color: var(--bg-color); color: var(--text-main); display: flex; flex-direction: column; height: 100vh; }
        header { background-color: var(--card-bg); border-bottom: 1px solid var(--border); padding: 1rem 2rem; display: flex; justify-content: space-between; align-items: center; }
        h1 { color: var(--primary); font-size: 1.5rem; }
        main { flex: 1; max-width: 900px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; padding: 1.5rem; gap: 1rem; }
        .chat-container { flex: 1; background: var(--card-bg); border: 1px solid var(--border); border-radius: 1rem; display: flex; flex-direction: column; overflow: hidden; }
        .messages-area { flex: 1; padding: 1.5rem; overflow-y: auto; display: flex; flex-direction: column; gap: 1rem; }
        .message { max-width: 75%; padding: 0.8rem 1.2rem; border-radius: 1rem; line-height: 1.5; }
        .message.user { background: var(--primary); color: white; align-self: flex-end; }
        .message.ai { background: #f1f5f9; align-self: flex-start; border: 1px solid var(--border); }
        .input-area { padding: 1rem; border-top: 1px solid var(--border); display: flex; gap: 0.8rem; background: var(--card-bg); }
        input { flex: 1; padding: 0.8rem; border: 1px solid var(--border); border-radius: 0.5rem; font-size: 1rem; outline: none; }
        button { background: var(--primary); color: white; border: none; padding: 0 1.5rem; border-radius: 0.5rem; font-weight: bold; cursor: pointer; }
        footer { text-align: center; padding: 1rem; font-size: 0.8rem; color: #64748b; border-top: 1px solid var(--border); background: var(--card-bg); }
    </style>
</head>
<body>
    <header>
        <h1>نُهى - المساعد التعليمي الذكي</h1>
        <div>
            <label>اسمك: <input type="text" id="childName" value="صديقي" style="padding:0.3rem;width:120px;"></label>
        </div>
    </header>
    <main>
        <div class="chat-container">
            <div class="messages-area" id="messagesArea">
                <div class="message ai">أهلاً بك! أنا نُهى، مساعدتك التعليمية الذكية. كيف يمكنني مساعدتك اليوم؟</div>
            </div>
            <div class="input-area">
                <input type="text" id="messageInput" placeholder="اكتب سؤالك هنا..." onkeydown="if(event.key==='Enter')sendMessage()">
                <button onclick="sendMessage()">إرسال</button>
            </div>
        </div>
    </main>
    <footer>جميع الحقوق محفوظة لأعمال علي عبد النبي لصيانة المعدات المكتبية والحلول البرمجية © 2026</footer>
    <script>
        async function sendMessage() {
            const input = document.getElementById('messageInput');
            const nameInput = document.getElementById('childName');
            const area = document.getElementById('messagesArea');
            const text = input.value.trim();
            if(!text) return;
            
            const uDiv = document.createElement('div');
            uDiv.className = 'message user';
            uDiv.textContent = text;
            area.appendChild(uDiv);
            input.value = '';
            area.scrollTop = area.scrollHeight;

            const aiDiv = document.createElement('div');
            aiDiv.className = 'message ai';
            aiDiv.textContent = 'جاري التفكير...';
            area.appendChild(aiDiv);
            area.scrollTop = area.scrollHeight;

            try {
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({child_name: nameInput.value.trim()||'صديقي', stage: 'buds', message: text})
                });
                const data = await res.json();
                aiDiv.textContent = res.ok ? data.reply : (data.detail || 'حدث خطأ.');
            } catch(e) {
                aiDiv.textContent = 'تعذر الاتصال بالخادم.';
            }
            area.scrollTop = area.scrollHeight;
        }
    </script>
</body>
</html>"""

@app.get("/api/status")
async def root():
    return {"status": "ok", "service": APP_TITLE, "model": get_model_name(), "copyright": COPYRIGHT_NOTICE}


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_nuha(request: ChatRequest):
    safety_result = check_safety(message=request.message, stage=request.stage)
    if not safety_result.allowed:
        return ChatResponse(
            reply=safety_result.safe_reply,
            stage=request.stage,
            model_used=get_model_name(),
        )

    try:
        client = get_gemini_client()
        model_name = get_model_name()
        system_instruction = build_system_instruction(
            stage=request.stage,
            child_name=request.child_name,
            age=request.age,
        )
        user_prompt = build_user_prompt(
            message=request.message,
            child_name=request.child_name,
        )
        config = build_generate_config(
            stage=request.stage,
            system_instruction=system_instruction,
        )

        # تشغيل الاستدعاء مع إعادة المحاولة عند الضغط المؤقت ومهلة 35 ثانية
        response = await asyncio.wait_for(
            asyncio.to_thread(
                generate_with_retry,
                client,
                model_name,
                user_prompt,
                config,
                3,
            ),
            timeout=90.0,
        )

        reply_text = (response.text or "").strip()
        if not reply_text:
            reply_text = (
                "أهلاً بك! لم أتمكن من صياغة إجابة الآن، جرّب أن تسألني بطريقة أخرى."
            )

        return ChatResponse(
            reply=reply_text,
            stage=request.stage,
            model_used=model_name,
        )

    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="استغرق الاتصال وقتاً أطول من المعتاد؛ يرجى المحاولة مرة أخرى.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"حدث خطأ أثناء المعالجة: {exc}",
        ) from exc


@app.post("/api/chat/stream")
async def chat_with_nuha_stream(request: ChatRequest):
    model_name = get_model_name()
    safety_result = check_safety(message=request.message, stage=request.stage)
    if not safety_result.allowed:
        async def blocked_stream():
            payload = {
                "chunk": safety_result.safe_reply,
                "done": True,
                "stage": request.stage,
                "model_used": model_name,
                "copyright": COPYRIGHT_NOTICE,
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    client = get_gemini_client()
    system_instruction = build_system_instruction(
        stage=request.stage,
        child_name=request.child_name,
        age=request.age,
    )
    user_prompt = build_user_prompt(
        message=request.message,
        child_name=request.child_name,
    )
    config = build_generate_config(
        stage=request.stage,
        system_instruction=system_instruction,
    )

    async def event_generator():
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        error_holder: list[str] = []
        loop = asyncio.get_running_loop()

        def producer():
            retries = 3
            try:
                for attempt in range(retries):
                    try:
                        for part in client.models.generate_content_stream(
                            model=model_name,
                            contents=user_prompt,
                            config=config,
                        ):
                            text_part = getattr(part, "text", None)
                            if text_part:
                                loop.call_soon_threadsafe(queue.put_nowait, text_part)
                        break
                    except Exception as err:
                        if _is_transient_overload(err) and attempt < retries - 1:
                            time.sleep(1.5 * (attempt + 1))
                            continue
                        error_holder.append(str(err))
                        break
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        producer_task = asyncio.create_task(asyncio.to_thread(producer))
        try:
            while True:
                item = await asyncio.wait_for(queue.get(), timeout=90.0)
                if item is None:
                    break
                payload = {"chunk": item, "done": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            if error_holder:
                err_payload = {"error": error_holder[0], "done": True}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
            else:
                done_payload = {
                    "chunk": "",
                    "done": True,
                    "stage": request.stage,
                    "model_used": model_name,
                    "copyright": COPYRIGHT_NOTICE,
                }
                yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        except asyncio.TimeoutError:
            timeout_payload = {
                "error": "انتهت مهلة الاتصال أثناء البث؛ يرجى المحاولة مرة أخرى.",
                "done": True,
            }
            yield f"data: {json.dumps(timeout_payload, ensure_ascii=False)}\n\n"
        finally:
            if not producer_task.done():
                producer_task.cancel()

    return StreamingResponse(event_generator(), media_type="text/event-stream")