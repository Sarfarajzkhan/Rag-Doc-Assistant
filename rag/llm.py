"""Answer generation with Claude through the official Anthropic SDK (streaming)."""

from collections.abc import Iterator

import anthropic

from .config import settings
from .prompt import SYSTEM_PROMPT, build_user_message
from .vector_store import Hit

_client: anthropic.Anthropic | None = None


class MissingAPIKeyError(RuntimeError):
    """Raised when no Anthropic credentials are configured."""


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment
        _client = anthropic.Anthropic()
    return _client


def stream_answer(question: str, hits: list[Hit], history: list[dict] | None = None) -> Iterator[str]:
    """Yield answer text as it streams. `history` holds earlier {"role", "content"} turns."""
    messages = list(history or []) + [{"role": "user", "content": build_user_message(question, hits)}]
    try:
        stream_manager = get_client().beta.messages.stream(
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
