from typing import Literal

from pydantic import BaseModel, Field


class LLMRequestReport(BaseModel):
    stage: str
    estimated_input_tokens: int
    token_budget: int
    output_allowance: int
    actual_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    actual_total_tokens: int | None = None
    reduction_reason: str | None = None
    file_count: int = 0
    retry_attempts: int = 0
    status: Literal[
        "completed", "over_budget", "size_rejected", "rate_limited",
        "upstream_unavailable", "failed"
    ]
    provider_error: str | None = None
    rate_headers: dict[str, str] = Field(default_factory=dict)
