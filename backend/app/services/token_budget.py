"""Conservative, offline request-size estimates for OpenAI-compatible tool calls."""

import json
import math
import random
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from uuid import uuid4

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from app.core.config import Settings

MAX_EDIT_OUTPUT_TOKENS = 2048


def edit_output_cap(settings: Settings) -> int:
    # Older installations may still configure 4096 in their environment.
    return min(settings.groq_edit_output_tokens, MAX_EDIT_OUTPUT_TOKENS)


def estimate_input_tokens(schema: type[BaseModel], system: str, data: dict) -> int:
    # Match the JSON-schema response format sent by ChatOpenAI. Code and escaped
    # strings can tokenize densely, so use a conservative bytes-per-token estimate.
    function = convert_to_openai_tool(schema, strict=True)["function"]
    payload = json.dumps(
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": function["name"], "strict": True, "schema": function["parameters"],
            }},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return math.ceil(len(payload.encode("utf-8")) / 2) + 128


def edit_output_estimate(contents: dict[str, str]) -> int:
    # Reserve space for reasoning, required metadata, and new files as well as
    # complete replacements of supplied source files.
    source = sum(len(value.encode("utf-8")) for value in contents.values())
    base = 3072 if not contents else 2048
    return base + math.ceil(source / 2.5) + 400 * max(0, len(contents) - 1)


def output_allowance(settings: Settings, schema: type[BaseModel], data: dict) -> int:
    if schema.__name__ in {"EditBatch", "TargetedBatch"}:
        # Reasoning tokens count against the completion limit too. Reserve the
        # configured cap for one edit, including JSON and reasoning overhead.
        return edit_output_cap(settings)
    return settings.groq_output_tokens


def fits(settings: Settings, estimate: int, allowance: int | None = None) -> bool:
    return estimate + (allowance if allowance is not None else settings.groq_output_tokens) <= int(
        settings.groq_token_budget * settings.groq_budget_utilization
    )


def rate_headers(headers) -> dict[str, str]:
    allowed = {
        "retry-after",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
    }
    result = {}
    for key, value in headers.items():
        key = key.lower()
        if key not in allowed or len(value) > 80:
            continue
        if re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|m|s)?)+", value):
            result[key] = value
        elif key == "retry-after" and re.fullmatch(
            r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} "
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
            r"\d{4} \d{2}:\d{2}:\d{2} GMT",
            value,
        ):
            try:
                parsedate_to_datetime(value)
            except (ValueError, TypeError, OverflowError):
                continue
            result[key] = value
    return result


def retry_delay(headers: dict[str, str], attempt: int) -> float:
    value = headers.get("retry-after")
    if value:
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    if headers.get("x-ratelimit-remaining-requests") == "0":
        reset = headers.get("x-ratelimit-reset-requests", "")
    else:
        reset = headers.get("x-ratelimit-reset-tokens", "")
    if reset:
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|m|s)", reset)
        if parts:
            return sum(float(n) * {"ms": 0.001, "m": 60, "s": 1}[unit] for n, unit in parts)
    return float(2**attempt)


def backoff_delay(headers: dict[str, str], attempt: int) -> float:
    delay = retry_delay(headers, attempt)
    # Never shorten a provider-specified wait. Jitter only the fallback.
    if not any(key in headers for key in ("retry-after", "x-ratelimit-reset-tokens",
                                           "x-ratelimit-reset-requests")):
        delay += random.uniform(0, min(delay * 0.25, 1))
    return delay


def hard_quota(details: dict[str, str]) -> bool:
    message = details.get("message", "").lower()
    return bool(re.search(r"\b(?:rpd|tpd)\b|per day|daily (?:limit|quota)", message))


async def reserve_tokens(redis, key: str, amount: int, limit: int):
    """Reserve a rolling minute under the caller's distributed request lock.

    Return a reservation or the number of seconds until capacity becomes available.
    """
    seconds, micros = await redis.time()
    now = seconds + micros / 1_000_000
    await redis.zremrangebyscore(key, "-inf", now - 60)
    entries = await redis.zrange(key, 0, -1, withscores=True)
    used = sum(int((member.decode() if isinstance(member, bytes) else member).split(":")[1])
               for member, _ in entries)
    if used + amount > limit:
        for member, timestamp in entries:
            member = member.decode() if isinstance(member, bytes) else member
            used -= int(member.split(":")[1])
            if used + amount <= limit:
                return None, max(0.01, timestamp + 60 - now)
        return None, 60.0
    member = f"{uuid4().hex}:{amount}"
    await redis.zadd(key, {member: now})
    await redis.expire(key, 61)
    return member, 0.0


async def settle_tokens(redis, key: str, member: str, actual: int | None):
    if actual is None:
        return
    timestamp = await redis.zscore(key, member)
    if timestamp is not None:
        await redis.zrem(key, member)
        await redis.zadd(key, {f"{member.split(':')[0]}:{max(0, actual)}": timestamp})


def size_rejection(status: int, details: dict[str, str]) -> bool:
    if status == 413:
        return True
    if status != 429:
        return False
    message = details.get("message", "")
    match = re.search(r"limit\s+([\d,]+).*?requested\s+([\d,]+)", message, re.I)
    return bool(match and int(match[2].replace(",", "")) > int(match[1].replace(",", "")))
