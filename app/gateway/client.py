import logfire
from groq import Groq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL

from app.config import settings


# Production gateway config (used when PORTKEY_API_KEY is set):
#   - Fallback: primary @rag/<GROQ_MODEL> -> @brag/<GROQ_FAST_MODEL> on failure
#   - Cache: simple mode
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503],
    },
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/{settings.GROQ_FAST_MODEL}"}},
    ],
}


def extract_text_content(content) -> str:
    """Normalize LLM message content (str or Gemini block list) to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


class _StringContentGemini(ChatGoogleGenerativeAI):
    """ChatGoogleGenerativeAI subclass that guarantees string .content outputs."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        res = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in res.generations:
            gen.message.content = extract_text_content(gen.message.content)
        return res

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        res = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in res.generations:
            gen.message.content = extract_text_content(gen.message.content)
        return res


def get_gemini_llm(temperature: float = 0.0):
    """Return a Gemini chat model if GEMINI_API_KEY/GOOGLE_API_KEY is configured."""
    if not settings.GEMINI_API_KEY:
        return None
    return _StringContentGemini(
        model=settings.GEMINI_MODEL,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=temperature,
    )


class _CompatMessage:
    def __init__(self, content: str):
        self.content = content


class _CompatChoice:
    def __init__(self, message: _CompatMessage):
        self.message = message


class _CompatResponse:
    def __init__(self, content: str, provider: str = "gemini"):
        self.choices = [_CompatChoice(_CompatMessage(content))]
        self._provider = provider


class _ResilientCompletions:
    """
    Unified chat.completions interface:
      1. Portkey (if PORTKEY_API_KEY is set) OR Direct Groq primary -> Direct Groq fallback
      2. Automatic fallback to Gemini (GEMINI_MODEL) if Groq / Portkey fails (e.g. 429 limit)
    """

    def __init__(self, portkey_sdk: Portkey | None = None):
        self._portkey = portkey_sdk

    def _call_gemini(self, messages: list[dict], temperature: float) -> _CompatResponse:
        gemini = get_gemini_llm(temperature=temperature)
        if gemini is None:
            raise RuntimeError("Groq failed and GEMINI_API_KEY is not configured for fallback.")

        lc_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                lc_messages.append(("system", content))
            elif role == "assistant":
                lc_messages.append(("assistant", content))
            else:
                lc_messages.append(("human", content))

        result = gemini.invoke(lc_messages)
        return _CompatResponse(extract_text_content(result.content), provider="gemini")

    def create(self, **kwargs):
        messages = kwargs.get("messages", [])
        temperature = kwargs.get("temperature", 0.1)

        if self._portkey is not None:
            try:
                return self._portkey.chat.completions.create(**kwargs)
            except Exception as pk_err:
                logfire.warning(
                    f"⚠️ Portkey/Groq failed ({pk_err}); falling back to Gemini ({settings.GEMINI_MODEL})."
                )
                return self._call_gemini(messages, temperature)

        primary_key = settings.GROQ_API_KEY
        fallback_key = settings.GROQ_FALLBACK_API_KEY or primary_key
        requested_model = kwargs.pop("model", None) or settings.GROQ_MODEL

        try:
            client = Groq(api_key=primary_key)
            return client.chat.completions.create(model=requested_model, **kwargs)
        except Exception as primary_err:
            if fallback_key != primary_key or settings.GROQ_FAST_MODEL != requested_model:
                try:
                    logfire.warning(
                        f"⚠️ Primary Groq failed ({primary_err}); trying Groq fallback ({settings.GROQ_FAST_MODEL})."
                    )
                    fallback_client = Groq(api_key=fallback_key)
                    return fallback_client.chat.completions.create(
                        model=settings.GROQ_FAST_MODEL, **kwargs
                    )
                except Exception as fb_err:
                    logfire.warning(
                        f"⚠️ Groq fallback also failed ({fb_err}); switching to Gemini ({settings.GEMINI_MODEL})."
                    )
                    return self._call_gemini(messages, temperature)

            logfire.warning(
                f"⚠️ Groq limit/error ({primary_err}); switching to Gemini ({settings.GEMINI_MODEL})."
            )
            return self._call_gemini(messages, temperature)


class _ResilientChat:
    def __init__(self, portkey_sdk: Portkey | None = None):
        self.completions = _ResilientCompletions(portkey_sdk)


class _ResilientGatewayClient:
    def __init__(self, portkey_sdk: Portkey | None = None):
        self.chat = _ResilientChat(portkey_sdk)


_raw_portkey = (
    Portkey(api_key=settings.PORTKEY_API_KEY, config=GATEWAY_CONFIG)
    if settings.PORTKEY_API_KEY
    else None
)
portkey_client = _ResilientGatewayClient(_raw_portkey)


def get_langchain_llm(feature: str = "rag"):
    """
    Returns a resilient LangChain chat model:
      - Primary: Portkey (if PORTKEY_API_KEY set) or Direct Groq (GROQ_MODEL)
      - Secondary: Direct Groq fallback (if different key/model)
      - Ultimate Fallback: Gemini (GEMINI_MODEL) whenever Groq hits rate/token limits
    """
    fallbacks = []
    gemini = get_gemini_llm(temperature=0.0)

    if settings.PORTKEY_API_KEY:
        primary = ChatOpenAI(
            api_key=settings.PORTKEY_API_KEY,
            base_url=PORTKEY_GATEWAY_URL,
            model=f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}",
            temperature=0,
            default_headers=createHeaders(
                api_key=settings.PORTKEY_API_KEY,
                config=GATEWAY_CONFIG,
                metadata={
                    "feature": feature,
                    "_user": "rag-system",
                    "environment": "production",
                },
            ),
        )
        if gemini is not None:
            fallbacks.append(gemini)
        return primary.with_fallbacks(fallbacks) if fallbacks else primary

    primary = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0,
    )
    fallback_key = settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY
    if fallback_key != settings.GROQ_API_KEY or settings.GROQ_FAST_MODEL != settings.GROQ_MODEL:
        fallbacks.append(
            ChatGroq(
                api_key=fallback_key,
                model=settings.GROQ_FAST_MODEL,
                temperature=0,
            )
        )
    if gemini is not None:
        fallbacks.append(gemini)

    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"
