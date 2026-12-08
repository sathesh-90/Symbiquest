"""
Model access behind a tiny interface: `embed()` and `complete_json()`.

Chat and embeddings are configured separately because not every provider offers both:

  chat        openai | groq | fake      (LLM_PROVIDER, "auto" = OpenAI if its key is set, else Groq)
  embeddings  openai | local | fake     (EMBEDDING_PROVIDER, "auto" = OpenAI if its key is set, else local)

Groq is called through the OpenAI SDK pointed at Groq's OpenAI-compatible endpoint.
Groq has no embeddings API, so it pairs with the local all-MiniLM-L6-v2 model (ONNX,
bundled with ChromaDB; ~80 MB downloaded once, runs on CPU, no key needed).

Vectors from different embedding models are not comparable, so every embedder has a
`signature`; the vector store keeps one collection per signature and each document
records the signature it was indexed with.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from django.conf import settings

logger = logging.getLogger("suchitra")


class LLMError(Exception):
    """A failure talking to a model. `str(exc)` is safe to show to users."""


# --- Chat models -----------------------------------------------------------------

class ChatModel(ABC):
    name: str

    @abstractmethod
    def complete_json(self, system: str, messages: list[dict], max_tokens: int = 700) -> dict: ...


class OpenAICompatibleChat(ChatModel):
    """OpenAI's API, or any OpenAI-compatible endpoint (Groq)."""

    # Reasoning models (gpt-oss, qwen3) spend completion tokens thinking before they
    # write the JSON, so every call gets this much headroom on top of the answer budget.
    REASONING_HEADROOM = 1500

    def __init__(self, *, label: str, api_key: str, model: str, base_url: str | None = None,
                 reasoning_effort: str = "") -> None:
        if not api_key:
            key_name = "GROQ_API_KEY" if label == "Groq" else "OPENAI_API_KEY"
            raise LLMError(f"The assistant is not configured: {key_name} is missing.")
        self.name = f"{label}:{model}"
        self.label = label
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._client = _openai_client(api_key, base_url)

    def complete_json(self, system, messages, max_tokens=700):
        import openai

        kwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_tokens + (self.REASONING_HEADROOM if self.reasoning_effort else 0),
        }
        if settings.LLM_TEMPERATURE != "":
            kwargs["temperature"] = float(settings.LLM_TEMPERATURE)
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        for attempt in (1, 2):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except openai.BadRequestError as exc:
                # Groq validates JSON mode server-side and rejects malformed output; one retry
                # usually succeeds because sampling differs between attempts.
                if _error_code(exc) == "json_validate_failed" and attempt == 1:
                    logger.info("%s produced invalid JSON; retrying once", self.name)
                    continue
                raise translate_error(exc, self.label) from exc
            except openai.OpenAIError as exc:
                raise translate_error(exc, self.label) from exc
        content = response.choices[0].message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("%s returned non-JSON output: %r", self.name, content[:200])
            raise LLMError("The AI provider returned an unreadable response.") from exc
        if not isinstance(data, dict):
            raise LLMError("The AI provider returned an unreadable response.")
        return data


# --- Embedders -------------------------------------------------------------------

class Embedder(ABC):
    signature: str  # identifies the vector space; changes => re-index needed
    default_threshold: float  # minimum cosine similarity that counts as evidence

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIEmbedder(Embedder):
    BATCH = 100
    default_threshold = 0.30

    def __init__(self) -> None:
        if not settings.OPENAI_API_KEY:
            raise LLMError("The assistant is not configured: OPENAI_API_KEY is missing.")
        self.signature = f"openai-{settings.OPENAI_EMBEDDING_MODEL}"
        self._client = _openai_client(settings.OPENAI_API_KEY, None)

    def embed(self, texts):
        import openai

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            batch = [t.replace("\n", " ")[:8000] or " " for t in texts[start : start + self.BATCH]]
            try:
                response = self._client.embeddings.create(model=settings.OPENAI_EMBEDDING_MODEL, input=batch)
            except openai.OpenAIError as exc:
                raise translate_error(exc, "OpenAI") from exc
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors


class LocalEmbedder(Embedder):
    """all-MiniLM-L6-v2 via ONNX Runtime. Truncates input at 256 word-pieces (fine for ~900-char chunks)."""

    signature = "local-all-minilm-l6-v2"
    # Measured on the eval set: answerable questions' best match 0.48-0.76; the two
    # unanswerable ones 0.41-0.45 (topically close text exists). No threshold separates
    # those without overfitting, so this only drops clearly off-topic questions; the
    # chat model's refusal handles near misses.
    default_threshold = 0.25

    MAX_TOKENS = 256
    BATCH = 4  # measured: 4 peaks ~285 MB on the 107-page PDF, 8 ~370 MB, at the same CPU cost

    # The model files ChromaDB downloads (and the Docker image bakes in at build time).
    MODEL_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"

    def __init__(self) -> None:
        # The same model and the same maths as ChromaDB's ONNXMiniLM_L6_V2, so vectors stay
        # compatible with existing indexes, but run frugally. ChromaDB's wrapper uses ONNX
        # Runtime's defaults (a memory arena that only grows, one thread per host core) and pads
        # every input to 256 tokens; indexing a 107-page PDF that way peaked at ~560 MB, over the
        # 512 MB of a small cloud instance, which killed the server mid-index.
        try:
            if not (self.MODEL_DIR / "model.onnx").exists():
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                ONNXMiniLM_L6_V2()._download_model_if_not_exists()  # one-off ~80 MB download
            import onnxruntime as ort
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.MODEL_DIR / "tokenizer.json"))
            self._tokenizer.enable_truncation(max_length=self.MAX_TOKENS)
            self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")  # to the batch's longest text only
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            self._session = ort.InferenceSession(
                str(self.MODEL_DIR / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001 - first use downloads the model; network can fail
            logger.exception("Could not load the local embedding model")
            raise LLMError("The local embedding model could not be loaded. If this is the first run, check the "
                           "internet connection: the model (~80 MB) is downloaded once.") from exc

    def _embed_batch(self, texts):
        import numpy as np

        encoded = self._tokenizer.encode_batch([t or " " for t in texts])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        hidden = self._session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )[0]
        weights = mask[:, :, None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)  # mean pooling
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        return (pooled / norms).astype(np.float32).tolist()

    def embed(self, texts):
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self.BATCH):
                vectors.extend(self._embed_batch(texts[start : start + self.BATCH]))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Local embedding failed")
            raise LLMError("The local embedding model failed.") from exc
        return vectors


# --- Shared helpers --------------------------------------------------------------

def _openai_client(api_key: str, base_url: str | None):
    import openai

    return openai.OpenAI(api_key=api_key, base_url=base_url, timeout=settings.LLM_TIMEOUT_SECONDS, max_retries=2)


def _error_code(exc: Exception) -> str | None:
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]  # some providers nest the error object
    return (body or {}).get("code") if isinstance(body, dict) else getattr(exc, "code", None)


def translate_error(exc: Exception, label: str) -> LLMError:
    import openai

    expected = True  # known provider conditions: log one line, no traceback
    kind = {getattr(exc, "type", None), getattr(exc, "code", None), _error_code(exc)}
    if isinstance(exc, openai.BadRequestError) and "json_validate_failed" in kind:
        message = "The AI provider returned an unreadable response. Please try again."
    elif isinstance(exc, openai.AuthenticationError):
        message = f"{label} rejected the API key."
    elif isinstance(exc, openai.RateLimitError) and "insufficient_quota" in kind:
        # A 429 for an empty balance: retrying will never help, so don't suggest it.
        message = f"The {label} account has no credits remaining. An administrator needs to add billing credits."
    elif isinstance(exc, openai.RateLimitError):
        message = f"{label} is rate-limiting requests. Please try again shortly."
    elif isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        message = f"{label} could not be reached. Please try again."
    elif isinstance(exc, openai.NotFoundError):
        message = f"{label} does not recognise the configured model. Check the model name in .env."
    else:
        message = f"{label} returned an error."
        expected = False
    logger.warning("%s call failed (%s): %s", label, exc.__class__.__name__, message, exc_info=not expected)
    return LLMError(message)


# --- Offline fake (tests) ----------------------------------------------------------

class FakeEmbedder(Embedder):
    signature = "fake-hash-256"
    default_threshold = 0.30
    DIM = 256

    def embed(self, texts):
        vectors = []
        for text in texts:
            vec = [0.0] * self.DIM
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) > 2:
                    vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeChat(ChatModel):
    """Deterministic stand-in: answers by quoting the first source."""

    name = "fake"

    def complete_json(self, system, messages, max_tokens=700):
        prompt = messages[-1]["content"]
        if "standalone question" in system.lower():
            return {"question": prompt.rsplit("Follow-up question:", 1)[-1].strip()}
        match = re.search(r"\[(S\d+)\][^\n]*\n(.+)", prompt)
        if not match:
            return {"answerable": False, "answer": "", "sources": []}
        return {"answerable": True, "answer": f"{match.group(2)[:200]} [{match.group(1)}]", "sources": [match.group(1)]}


# --- Composition ------------------------------------------------------------------

class LLMClient:
    """What the rest of the app uses: one embedder + one chat model."""

    def __init__(self, embedder: Embedder, chat_factory) -> None:
        self.embedder = embedder
        self._chat_factory = chat_factory  # built lazily: indexing needs no chat key
        self._chat: ChatModel | None = None

    @property
    def chat(self) -> ChatModel:
        if self._chat is None:
            self._chat = self._chat_factory()
        return self._chat

    @property
    def embedding_signature(self) -> str:
        return self.embedder.signature

    @property
    def similarity_threshold(self) -> float:
        configured = settings.RAG["SIMILARITY_THRESHOLD"]
        return self.embedder.default_threshold if configured is None else configured

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embedder.embed(texts)

    def complete_json(self, system: str, messages: list[dict], max_tokens: int = 700) -> dict:
        return self.chat.complete_json(system, messages, max_tokens)


def resolve_chat_provider() -> str:
    provider = settings.LLM_PROVIDER
    if provider != "auto":
        return provider
    if settings.OPENAI_API_KEY:
        return "openai"
    if settings.GROQ_API_KEY:
        return "groq"
    raise LLMError("No chat model is configured: set OPENAI_API_KEY or GROQ_API_KEY in .env.")


def resolve_embedding_provider() -> str:
    provider = settings.EMBEDDING_PROVIDER
    if provider != "auto":
        return provider
    if settings.LLM_PROVIDER == "fake":
        return "fake"
    return "openai" if settings.OPENAI_API_KEY else "local"


def _build_chat() -> ChatModel:
    provider = resolve_chat_provider()
    if provider == "openai":
        return OpenAICompatibleChat(label="OpenAI", api_key=settings.OPENAI_API_KEY, model=settings.OPENAI_CHAT_MODEL)
    if provider == "groq":
        return OpenAICompatibleChat(label="Groq", api_key=settings.GROQ_API_KEY, model=settings.GROQ_CHAT_MODEL,
                                    base_url=settings.GROQ_BASE_URL, reasoning_effort=settings.GROQ_REASONING_EFFORT)
    if provider == "fake":
        return FakeChat()
    raise LLMError(f"Unknown LLM_PROVIDER: {provider!r} (use auto, openai, groq).")


def _build_embedder() -> Embedder:
    provider = resolve_embedding_provider()
    if provider == "openai":
        return OpenAIEmbedder()
    if provider == "local":
        return LocalEmbedder()
    if provider == "fake":
        return FakeEmbedder()
    raise LLMError(f"Unknown EMBEDDING_PROVIDER: {provider!r} (use auto, openai, local).")


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return LLMClient(_build_embedder(), _build_chat)
