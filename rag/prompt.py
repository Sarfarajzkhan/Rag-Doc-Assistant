"""Prompt construction: number each retrieved chunk so the model can cite it."""

from .vector_store import Hit

SYSTEM_PROMPT = """You are a document assistant. Answer the user's question using only the numbered \
sources provided in <sources>. Cite every claim with the source number in square brackets, e.g. [1] or [2][3]. \
If the sources do not contain the answer, say that the documents don't cover it instead of guessing. \
Keep answers concise and use bullet points for lists."""


def source_label(hit: Hit) -> str:
    meta = hit.document.metadata
    page = meta.get("page")
    return f"{meta.get('source', 'unknown')}" + (f", page {page}" if page else "")


def build_context(hits: list[Hit]) -> str:
    parts = []
    for n, hit in enumerate(hits, start=1):
        parts.append(f'<source id="{n}" label="{source_label(hit)}">\n{hit.document.page_content}\n</source>')
    return "<sources>\n" + "\n".join(parts) + "\n</sources>"


def build_user_message(question: str, hits: list[Hit]) -> str:
    return f"{build_context(hits)}\n\nQuestion: {question}"
