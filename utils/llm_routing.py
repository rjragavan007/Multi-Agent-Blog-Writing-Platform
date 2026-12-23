"""
llm_routing.py
Route worker LLM calls by task type and fall back to another model when one fails.

Usage in worker_node:
    from llm_routing import invoke_routed

    section_md = invoke_routed(
        [SystemMessage(content=WORKER_SYSTEM), HumanMessage(content=...)],
        requires_code=task.requires_code,
        spread=task.id,
    )
"""
import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Edit these if a model name changes. A wrong name fails (404), is printed, and the call falls back.
GPT_OSS_120B = "openai/gpt-oss-120b"
QWEN_27B = "qwen/qwen3.8-27b"
GEMINI_FLASH_LITE = "gemini-3.8-flash"

# Keep retries low so a 429 moves on to the next model instead of waiting on backoff.
MAX_RETRIES = 2

def _build_models() -> dict:
    models = {}

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        models["gpt-oss-120b"] = ChatGroq(model=GPT_OSS_120B, api_key=groq_key, max_retries=MAX_RETRIES)
        models["qwen-27b"] = ChatGroq(model=QWEN_27B, api_key=groq_key, max_retries=MAX_RETRIES)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        models["gemini-flash-lite"] = ChatGoogleGenerativeAI(
            model=GEMINI_FLASH_LITE, google_api_key=gemini_key, max_retries=MAX_RETRIES)

    if not models:
        raise ValueError("No API keys found. Set GROQ_API_KEY and/or GEMINI_API_KEY in .env")
    return models

MODELS = _build_models()

def _order(requires_code: bool, spread: int) -> list[str]:
    """Models to try, in order. Code sections go to the biggest model first.
    Prose sections alternate between Gemini and Qwen (by spread) to share the rate limits."""
    if requires_code:
        return ["gpt-oss-120b", "qwen-27b", "gemini-flash-lite"]
    if spread % 2 == 0:
        return ["gemini-flash-lite", "qwen-27b", "gpt-oss-120b"]
    return ["qwen-27b", "gemini-flash-lite", "gpt-oss-120b"]

def _to_text(msg) -> str:
    """Return plain text from a model reply (handles string or block-list content)."""
    content = msg.content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content)
    # some reasoning models put their thinking inside <think> tags
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def invoke_routed(messages, requires_code: bool = False, spread: int = 0) -> str:
    """Try each model in order; return the first non-empty text answer."""
    last_error = None
    for name in _order(requires_code, spread):
        llm = MODELS.get(name)
        if llm is None:  # its API key is not set
            continue
        try:
            text = _to_text(llm.invoke(messages))
            if text:
                print(f"[task-id] {spread} [routing] {name} ok (requires_code={requires_code})")
                return text
            print(f"[task-id] {spread} [routing] {name} returned empty text, trying next")
        except Exception as e:
            print(f"[task-id] {spread} [routing] {name} failed: {type(e).__name__}: {e}")
            last_error = e
    raise RuntimeError("All routed models failed or returned empty text") from last_error