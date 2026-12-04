import logfire
from groq import Groq
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL

from app.config import settings


# Production gateway config (used when PORTKEY_API_KEY is set):
#   - Fallback: primary @rag/<GROQ_MODEL> → @brag/<GROQ_FAST_MODEL> on failure
#   - Cache: simple mode
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503]
    },
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/{settings.GROQ_FAST_MODEL}"}},
    ]
}


class _DirectGroqCompletions:
    """Drop-in replacement for portkey_client.chat.completions when PORTKEY_API_KEY is not set."""

    def create(self, **kwargs):
        primary_key = settings.GROQ_API_KEY
        fallback_key = settings.GROQ_FALLBACK_API_KEY or primary_key
        requested_model = kwargs.pop("model", None) or settings.GROQ_MODEL

        try:
            client = Groq(api_key=primary_key)
            return client.chat.completions.create(model=requested_model, **kwargs)
        except Exception as primary_err:
            if fallback_key != primary_key or settings.GROQ_FAST_MODEL != requested_model:
                logfire.warning(
                    f"⚠️ Primary Groq call failed ({primary_err}); falling back to {settings.GROQ_FAST_MODEL}."
                )
                fallback_client = Groq(api_key=fallback_key)
                return fallback_client.chat.completions.create(
                    model=settings.GROQ_FAST_MODEL, **kwargs
                )
            raise


class _DirectGroqChat:
    def __init__(self):
        self.completions = _DirectGroqCompletions()


class _DirectGroqClient:
    def __init__(self):
        self.chat = _DirectGroqChat()


if settings.PORTKEY_API_KEY:
    portkey_client = Portkey(
        api_key=settings.PORTKEY_API_KEY,
        config=GATEWAY_CONFIG
    )
else:
    portkey_client = _DirectGroqClient()


def get_langchain_llm(feature: str = "rag"):
    """
    Returns a Portkey-backed ChatOpenAI when PORTKEY_API_KEY is configured,
    or falls back cleanly to direct ChatGroq (with fallback model/key) when
    PORTKEY_API_KEY is not set.
    """
    if not settings.PORTKEY_API_KEY:
        primary = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=0,
        )
        fallback_key = settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY
        if fallback_key != settings.GROQ_API_KEY or settings.GROQ_FAST_MODEL != settings.GROQ_MODEL:
            fallback = ChatGroq(
                api_key=fallback_key,
                model=settings.GROQ_FAST_MODEL,
                temperature=0,
            )
            return primary.with_fallbacks([fallback])
        return primary

    return ChatOpenAI(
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
                "environment": "production"
            }
        )
    )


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
