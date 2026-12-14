"""Answer generation with pluggable LLM providers.

Provider is chosen by RAG_LLM_PROVIDER (default "auto"):
  - "claude":     Anthropic Claude API (needs ANTHROPIC_API_KEY)
  - "groq":       open-source Llama models on Groq's free tier (needs GROQ_API_KEY)
  - "extractive": no LLM at all; returns the best-matching passages (free, offline)
  - "auto":       Claude if ANTHROPIC_API_KEY is set, else Groq if GROQ_API_KEY is set, else extractive
"""

import os
import re
from collections.abc import Iterator

from .config import settings
from .prompt import SYSTEM_PROMPT, build_user_message, source_label
from .vector_store import Hit


class MissingAPIKeyError(RuntimeError):
    """Raised when the selected provider has no API key configured."""


def resolve_provider() -> str:
    provider = settings.llm_provider.lower()
    if provider != "auto":
        return provider
    if os.getenv("ANTHROPIC_API_KEY"):
        return "claude"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "extractive"


def stream_answer(question: str, hits: list[Hit], history: list[dict] | None = None) -> Iterator[str]:
    """Yield answer text as it streams. `history` holds earlier {"role", "content"} turns."""
    provider = resolve_provider()
    if provider == "extractive":
        return _extractive_answer(hits)
    messages = list(history or []) + [{"role": "user", "content": build_user_message(question, hits)}]
    if provider == "claude":
        return _stream_claude(messages)
    if provider == "groq":
        return _stream_groq(messages)
    raise ValueError(f"Unknown RAG_LLM_PROVIDER: {provider}")


# ---------------------------------------------------------------- extractive (free)
def _extractive_answer(hits: list[Hit]) -> Iterator[str]:
    """No generation: show the most relevant passages verbatim, with their sources."""
    yield "**Most relevant passages from your documents:**\n\n"
    for n, hit in enumerate(hits[:3], start=1):
        # drop markdown heading marks so they don't render as giant headings inside the quote
        text = " ".join(re.sub(r"(?m)^\s*#+\s*", "", hit.document.page_content).split())
        yield f"**[{n}] {source_label(hit)}**\n\n> {text}\n\n"
    yield "_Retrieval-only mode: add a free `GROQ_API_KEY` to get generated answers with citations._"


# ---------------------------------------------------------------- Claude
def _stream_claude(messages: list[dict]) -> Iterator[str]:
    import anthropic

    try:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        stream_manager = client.beta.messages.stream(
            model=settings.llm_model,
            max_tokens=settings.max_tokens,
            system=SYSTEM_PROMPT,
            output_config={"effort": settings.llm_effort},
            # If a safety classifier declines, the API retries on a fallback model inside the same call
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=messages,
        )
        with stream_manager as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
    except TypeError as e:  # the SDK raises TypeError when it cannot find any credentials
        if "authentication" in str(e).lower():
            raise MissingAPIKeyError("ANTHROPIC_API_KEY is not set") from e
        raise
    if final.stop_reason == "refusal":
        yield "\n\n_The model declined to answer this question._"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_(Answer truncated: increase RAG_MAX_TOKENS.)_"


# ---------------------------------------------------------------- Groq (free tier)
def _stream_groq(messages: list[dict]) -> Iterator[str]:
    from groq import Groq

    if not os.getenv("GROQ_API_KEY"):
        raise MissingAPIKeyError("GROQ_API_KEY is not set")
    client = Groq()  # reads GROQ_API_KEY
    stream = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
        max_completion_tokens=min(settings.max_tokens, 2048),
        temperature=0.1,  # low temperature keeps answers close to the sources
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta
