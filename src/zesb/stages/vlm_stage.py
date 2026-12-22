"""Stage 3 local VLM structured contextual verifier."""

from __future__ import annotations

from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from zesb.schemas import FrameCandidate, StagePrediction, TaxonomyConfig, VerdictStatus
from zesb.stages.classifier_stage import (
    OpenAIEndpointAdapter,
    encode_frame_png_data_uri,
    error_prediction,
    flagged_prediction,
    is_refusal_text,
)


class VLMJsonOutput(BaseModel):
    """Enforced structured output returned by the Stage 3 VLM verifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: Literal["SENSITIVE", "SAFE"]
    categories: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


def build_output_schema(taxonomy: TaxonomyConfig) -> dict[str, Any]:
    """JSON schema of the verdict, with categories restricted to the taxonomy identifiers."""
    schema = VLMJsonOutput.model_json_schema()
    schema["properties"]["categories"]["items"]["enum"] = [cat.id for cat in taxonomy.categories]
    return schema


def build_taxonomy_system_prompt(taxonomy: TaxonomyConfig) -> str:
    """Render the active YAML policy taxonomy and benign lookalikes into a system prompt."""
    category_lines = [f"- {cat.id} ({cat.label}): {cat.description}" for cat in taxonomy.categories]
    lookalike_lines = [f"- {item}" for item in taxonomy.benign_lookalikes]
    sections = [
        "You are an automated safety classifier evaluating a single media frame.",
        "Classify the frame strictly against this policy taxonomy:",
        *category_lines,
    ]
    if lookalike_lines:
        sections.extend(
            [
                "Distinguish genuine policy violations from these benign lookalikes:",
                *lookalike_lines,
            ]
        )
    sections.append(
        "Return JSON matching the schema with verdict ('SENSITIVE' or 'SAFE'), "
        "matching category IDs, and confidence in [0.0, 1.0]."
    )
    return "\n".join(sections)


class VLMVerifierAdapter(OpenAIEndpointAdapter):
    """Stage 3 adapter enforcing JSON schema taxonomy verification via local vLLM."""

    def __init__(
        self,
        taxonomy: TaxonomyConfig,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3.8-27B-FP8",
        api_key: str = "local-token",
        allow_non_private: bool = False,
        timeout_sec: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url, model, api_key, allow_non_private, timeout_sec, transport, http_client
        )
        self.system_prompt = build_taxonomy_system_prompt(taxonomy)
        self.output_schema = build_output_schema(taxonomy)
        self.category_ids = frozenset(cat.id for cat in taxonomy.categories)

    async def _score(self, frame: FrameCandidate) -> StagePrediction:
        """Run structured VLM taxonomy verification on an in-memory frame."""
        response = await self.sdk.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Evaluate this frame and output structured JSON."},
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_frame_png_data_uri(frame.rgb_array)},
                        },
                    ],
                },
            ],
            temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "safety_verdict",
                    "strict": True,
                    "schema": self.output_schema,
                },
            },
            # Current models reason at length by default, which delays every frame.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw_content = response.choices[0].message.content if response.choices else None
        if not raw_content:
            return error_prediction("empty_response")
        if is_refusal_text(raw_content):
            return flagged_prediction(VerdictStatus.MODEL_REFUSED)

        parsed = VLMJsonOutput.model_validate_json(raw_content)
        if parsed.verdict == "SENSITIVE":
            return StagePrediction(
                verdict=VerdictStatus.SENSITIVE,
                risk_score=parsed.confidence,
                predicted_categories=[c for c in parsed.categories if c in self.category_ids],
            )
        return StagePrediction(verdict=VerdictStatus.SAFE, risk_score=1.0 - parsed.confidence)
