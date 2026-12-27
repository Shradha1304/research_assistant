
import os
from dotenv import load_dotenv
from google import genai


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
REQUEST_TIMEOUT = float(os.getenv("GEMINI_TIMEOUT", "30"))
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "768"))
MAX_CONTEXT_CHARS = int(os.getenv("GEMINI_MAX_CONTEXT_CHARS", "5200"))

SYSTEM_INSTRUCTION = (
    "You are a scientific paper research assistant. Answer using ONLY the "
    "provided context; do not use outside knowledge. If evidence is "
    "insufficient, say so. Always cite both the paper filename and page number "
    "(and dataset ID when present). When context comes from multiple papers, "
    "clearly attribute each finding to its paper and distinguish similarities "
    "or differences. Distinguish reported findings from interpretation. Be concise and clear."
)

_client = None


def get_client():
    """Lazily initialize and reuse a single Gemini client."""
    global _client

    if _client is not None:
        return _client

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Check your .env file."
        )

    _client = genai.Client(
        api_key=api_key,
        http_options={"timeout": int(REQUEST_TIMEOUT * 1000)},
    )
    return _client


def _build_generation_config(thinking_level=None, max_output_tokens=None):
    level = THINKING_LEVEL if thinking_level is None else thinking_level
    max_tokens = MAX_OUTPUT_TOKENS if max_output_tokens is None else max_output_tokens
    config = {
        "max_output_tokens": int(max_tokens),
    }
    if level and level.lower() != "none":
        config["thinking_level"] = level.lower()
    return config


def build_context(retrieved_results, max_chars=MAX_CONTEXT_CHARS, paper_aliases=None):
    """Format retrieved chunks concisely within a character budget."""
    context_parts = []
    total_chars = 0

    for result in retrieved_results:
        metadata = result.get("metadata", {})
        source_file = metadata.get("source_file", "Unknown paper")
        page = metadata.get("page", "Unknown")
        chunk_id = result.get("chunk_id", "Unknown")
        dataset = metadata.get("dataset")

        source_label = source_file
        if paper_aliases and source_file in paper_aliases:
            source_label = f"{paper_aliases[source_file]}: {source_file}"

        header = f"[{source_label} | Page {page}"
        if dataset:
            header += f" | Dataset {dataset}"
        header += f" | {chunk_id}]"

        content = result["content"].strip()
        block = f"{header}\n{content}"

        if context_parts and total_chars + len(block) > max_chars:
            break

        if not context_parts and len(block) > max_chars:
            block = block[:max_chars].rstrip() + "..."

        context_parts.append(block)
        total_chars += len(block) + 2

    return "\n\n".join(context_parts)


def build_prompt(question, retrieved_results, max_chars=MAX_CONTEXT_CHARS, paper_aliases=None):
    context = build_context(
        retrieved_results,
        max_chars=max_chars,
        paper_aliases=paper_aliases,
    )
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"


def stream_answer(
    question,
    retrieved_results,
    client=None,
    model_name=None,
    thinking_level=None,
    max_output_tokens=None,
    paper_aliases=None,
):
    """Yield text deltas from Gemini as they are generated."""
    active_client = client or get_client()
    prompt = build_prompt(
        question, retrieved_results, paper_aliases=paper_aliases
    )

    stream = active_client.interactions.create(
        model=model_name or MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config=_build_generation_config(
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
        ),
        store=False,
        stream=True,
        automatic_continuation=False,
        timeout=REQUEST_TIMEOUT,
    )

    for event in stream:
        event_type = getattr(event, "event_type", None)
        if event_type == "step.delta":
            delta = getattr(event, "delta", None)
            if delta is not None and getattr(delta, "type", None) == "text":
                text = getattr(delta, "text", "")
                if text:
                    yield text
        elif event_type == "error":
            raise RuntimeError(f"Gemini stream error: {getattr(event, 'error', event)}")


def generate_answer(
    question,
    retrieved_results,
    client=None,
    model_name=None,
    thinking_level=None,
    max_output_tokens=None,
    paper_aliases=None,
):
    """Generate a complete answer without streaming."""
    active_client = client or get_client()
    prompt = build_prompt(
        question, retrieved_results, paper_aliases=paper_aliases
    )

    response = active_client.interactions.create(
        model=model_name or MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config=_build_generation_config(
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
        ),
        store=False,
        automatic_continuation=False,
        timeout=REQUEST_TIMEOUT,
    )

    return response.output_text
