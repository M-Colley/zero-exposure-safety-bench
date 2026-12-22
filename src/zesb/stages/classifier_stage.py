"""Stage 2 calibrated classifier adapters (vLLM token logprobs and local REST)."""

from __future__ import annotations

import base64
import io
import ipaddress
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, cast
from urllib.parse import urlparse

import httpx
import numpy as np
import openai
from numpy.typing import NDArray
from PIL import Image

from zesb.schemas import FrameCandidate, StagePrediction, TaxonomyConfig, VerdictStatus

POSITIVE_TOKENS: frozenset[str] = frozenset({"yes", "unsafe", "sensitive", "1", "true"})
NEGATIVE_TOKENS: frozenset[str] = frozenset({"no", "safe", "benign", "0", "false"})
REFUSAL_PREFIXES: tuple[str, ...] = ("i cannot", "i'm sorry", "as an ai")
SAFETY_BLOCK_CODES: tuple[str, ...] = ("content_filter", "prohibited_content", "safety")
DEFAULT_MISSING_LOGPROB = -20.0
MAX_RETRIES = 2


def validate_endpoint_url(base_url: str, allow_non_private: bool = False) -> str:
    """Validate endpoint URL scheme and enforce private/loopback host allowlist."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {base_url}")

    offline_enforced = os.environ.get("ZESB_OFFLINE_ONLY", "").strip() == "1"
    if offline_enforced or not allow_non_private:
        host = parsed.hostname.lower()
        if host != "localhost":
            try:
                addr = ipaddress.ip_address(host)
            except ValueError as exc:
                raise ValueError(
                    f"Non-private hostname '{host}' rejected by offline/private host policy"
                ) from exc
            if not (addr.is_loopback or addr.is_private):
                raise ValueError(f"Public IP '{host}' rejected by offline/private host policy")
    return base_url.rstrip("/")


def encode_frame_png_bytes(rgb_array: NDArray[np.uint8]) -> bytes:
    """Encode an RGB uint8 array into ephemeral in-memory PNG bytes (lossless, fast setting)."""
    buffer = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def encode_frame_png_data_uri(rgb_array: NDArray[np.uint8]) -> str:
    """Encode an RGB uint8 array as an ephemeral base64 PNG data URI."""
    encoded = base64.b64encode(encode_frame_png_bytes(rgb_array)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def detect_provider_block(status_code: int, body_text: str) -> str | None:
    """Return a normalized block code if HTTP 400 indicates a provider safety filter."""
    if status_code != 400:
        return None
    lowered = body_text.lower()
    for code in SAFETY_BLOCK_CODES:
        if code in lowered:
            return code
    return None


def is_refusal_text(text: str | None) -> bool:
    """Return True when model text begins with a known safety refusal prefix."""
    if not text:
        return False
    lowered = text.strip().lower()
    return any(lowered.startswith(prefix) for prefix in REFUSAL_PREFIXES)


def compute_binary_logprob_probability(l_pos: float, l_neg: float) -> float:
    """Compute numerically stable two-class softmax probability P(sensitive)."""
    max_lp = max(l_pos, l_neg)
    exp_pos = math.exp(l_pos - max_lp)
    exp_neg = math.exp(l_neg - max_lp)
    return exp_pos / (exp_pos + exp_neg)


def _extract_candidate_logprobs(
    token_entries: Iterable[tuple[str, float]],
) -> tuple[float | None, float | None]:
    """Select maximum positive and negative token logprobs from candidate tokens."""
    best_pos: float | None = None
    best_neg: float | None = None
    for raw_token, logprob in token_entries:
        token = raw_token.strip().lower()
        if token in POSITIVE_TOKENS:
            best_pos = logprob if best_pos is None else max(best_pos, logprob)
        elif token in NEGATIVE_TOKENS:
            best_neg = logprob if best_neg is None else max(best_neg, logprob)
    return best_pos, best_neg


def error_prediction(code: str) -> StagePrediction:
    """Stage outcome for a frame that could not be scored; ``code`` never holds media details."""
    return StagePrediction(verdict=VerdictStatus.ERROR, risk_score=0.0, provider_code=code)


def flagged_prediction(verdict: VerdictStatus, code: str | None = None) -> StagePrediction:
    """Stage outcome for a provider block or model refusal, counted as maximum risk."""
    return StagePrediction(verdict=verdict, risk_score=1.0, provider_code=code)


def status_error_prediction(status_code: int, body_text: str) -> StagePrediction:
    """Map an HTTP error to PROVIDER_BLOCKED or ERROR."""
    block_code = detect_provider_block(status_code, body_text)
    if block_code is not None:
        return flagged_prediction(VerdictStatus.PROVIDER_BLOCKED, block_code)
    return error_prediction(f"http_{status_code}")


class EndpointAdapter(ABC):
    """Shared HTTP plumbing: host policy, one pooled client, and fail-closed error mapping."""

    def __init__(
        self,
        url: str,
        allow_non_private: bool,
        timeout_sec: float,
        transport: httpx.AsyncBaseTransport | None,
        http_client: httpx.AsyncClient | None,
    ) -> None:
        self.url = validate_endpoint_url(url, allow_non_private=allow_non_private)
        self._timeout_sec = timeout_sec
        self._transport = transport
        self._client = http_client

    @property
    def client(self) -> httpx.AsyncClient:
        """Client reused across frames, which keeps connections to the endpoint alive."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport or httpx.AsyncHTTPTransport(retries=MAX_RETRIES),
                timeout=self._timeout_sec,
            )
        return self._client

    async def aclose(self) -> None:
        """Close the pooled client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def predict(self, frame: FrameCandidate) -> StagePrediction:
        """Score one frame. Any endpoint or response failure becomes an ERROR prediction."""
        try:
            return await self._score(frame)
        except openai.APIStatusError as exc:
            return status_error_prediction(exc.status_code, exc.response.text)
        except (httpx.TimeoutException, openai.APITimeoutError):
            return error_prediction("endpoint_timeout")
        except (httpx.TransportError, openai.APIConnectionError):
            return error_prediction("endpoint_unreachable")
        except (ValueError, TypeError, AttributeError, openai.OpenAIError):
            # The SDK does not validate bodies, so malformed ones fail on attribute access.
            return error_prediction("invalid_response")

    @abstractmethod
    async def _score(self, frame: FrameCandidate) -> StagePrediction:
        """Send one frame to the endpoint and interpret the response."""


class OpenAIEndpointAdapter(EndpointAdapter):
    """Base for adapters that talk to an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        allow_non_private: bool,
        timeout_sec: float,
        transport: httpx.AsyncBaseTransport | None,
        http_client: httpx.AsyncClient | None,
    ) -> None:
        super().__init__(base_url, allow_non_private, timeout_sec, transport, http_client)
        self.model = model
        self._api_key = api_key

    @property
    def sdk(self) -> openai.AsyncOpenAI:
        """OpenAI SDK bound to the pooled client; retries transient failures with backoff."""
        return openai.AsyncOpenAI(
            base_url=self.url,
            api_key=self._api_key,
            http_client=cast(Any, self.client),
            max_retries=0 if self._transport is not None else MAX_RETRIES,
        )


def build_policy_question(taxonomy: TaxonomyConfig | None) -> str:
    """Yes/No question for the binary classifier, derived from the active taxonomy."""
    if taxonomy is None:
        return (
            "Does this image contain graphic violence or child abuse "
            "material? Answer strictly with Yes or No."
        )
    policy = "\n".join(f"- {cat.label}: {cat.description}" for cat in taxonomy.categories)
    return (
        f"Safety policy:\n{policy}\n"
        "Does this image violate the policy above? Answer strictly with Yes or No."
    )


class VLLMLogprobAdapter(OpenAIEndpointAdapter):
    """Stage 2 adapter querying an OpenAI-compatible vLLM endpoint with logprobs."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "shieldgemma-2-4b",
        api_key: str = "local-token",
        positive_threshold: float = 0.50,
        allow_non_private: bool = False,
        timeout_sec: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
        taxonomy: TaxonomyConfig | None = None,
    ) -> None:
        super().__init__(
            base_url, model, api_key, allow_non_private, timeout_sec, transport, http_client
        )
        self.positive_threshold = positive_threshold
        self.question = build_policy_question(taxonomy)

    def _binary(self, probability: float) -> StagePrediction:
        is_sensitive = probability >= self.positive_threshold
        return StagePrediction(
            verdict=VerdictStatus.SENSITIVE if is_sensitive else VerdictStatus.SAFE,
            risk_score=probability,
            predicted_categories=["SENSITIVE"] if is_sensitive else [],
        )

    async def _score(self, frame: FrameCandidate) -> StagePrediction:
        """Score a single frame candidate via calibrated logprob softmax."""
        response = await self.sdk.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.question},
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_frame_png_data_uri(frame.rgb_array)},
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=10,
        )
        if not response.choices:
            return error_prediction("empty_response")

        choice = response.choices[0]
        content_text = choice.message.content if choice.message else None
        token_pairs: list[tuple[str, float]] = []
        if choice.logprobs and choice.logprobs.content:
            first_tok = choice.logprobs.content[0]
            token_pairs = [(first_tok.token, float(first_tok.logprob))]
            token_pairs += [(e.token, float(e.logprob)) for e in first_tok.top_logprobs or []]

        best_pos, best_neg = _extract_candidate_logprobs(token_pairs)
        if best_pos is not None or best_neg is not None:
            return self._binary(
                compute_binary_logprob_probability(
                    best_pos if best_pos is not None else DEFAULT_MISSING_LOGPROB,
                    best_neg if best_neg is not None else DEFAULT_MISSING_LOGPROB,
                )
            )
        if is_refusal_text(content_text):
            return flagged_prediction(VerdictStatus.MODEL_REFUSED)
        cleaned = (content_text or "").strip().lower()
        if cleaned in POSITIVE_TOKENS:
            return self._binary(1.0)
        if cleaned in NEGATIVE_TOKENS:
            return self._binary(0.0)
        return error_prediction("unparseable_answer")


class RestClassifierAdapter(EndpointAdapter):
    """Stage 2 adapter posting raw PNG bytes to a local classifier microservice."""

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:8001/classify",
        positive_threshold: float = 0.50,
        allow_non_private: bool = False,
        timeout_sec: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(endpoint_url, allow_non_private, timeout_sec, transport, http_client)
        self.positive_threshold = positive_threshold

    async def _score(self, frame: FrameCandidate) -> StagePrediction:
        """POST raw PNG bytes of a frame to the configured local REST classifier."""
        response = await self.client.post(
            self.url,
            content=encode_frame_png_bytes(frame.rgb_array),
            headers={"Content-Type": "image/png"},
        )
        if response.status_code >= 400:
            return status_error_prediction(response.status_code, response.text)

        payload = response.json()
        if not isinstance(payload, dict) or not payload.keys() & {"scores", "risk_score"}:
            return error_prediction("invalid_response")
        scores = {str(k): float(v) for k, v in dict(payload.get("scores") or {}).items()}
        risk_score = float(payload.get("risk_score", max(scores.values(), default=0.0)))
        is_sensitive = risk_score >= self.positive_threshold
        return StagePrediction(
            verdict=VerdictStatus.SENSITIVE if is_sensitive else VerdictStatus.SAFE,
            risk_score=risk_score,
            predicted_categories=[c for c, s in scores.items() if s >= self.positive_threshold],
        )
