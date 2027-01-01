from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, TypedDict

from google import genai
from google.genai import types

from app.utilities import load_dotenv_file


class GroundingConfigDict(TypedDict, total=False):
    api_key: str | None
    api_key_env: str
    api_version: str
    env_file: str | None
    model: str
    rpm_limit: int
    tpm_limit: int
    rpd_limit: int
    timeout_seconds: float
    temperature: float
    max_output_tokens: int
    system_instruction: str | None
    client_factory: Callable[[str], Any] | None


@dataclass
class RateLimitStatus:
    allowed: bool
    reason: str
    rpm_used: int
    rpm_limit: int
    tpm_used: int
    tpm_limit: int
    rpd_used: int
    rpd_limit: int


@dataclass
class GroundingResult:
    ok: bool
    mode: str
    text: str
    sources: list[dict[str, str]] = field(default_factory=list)
    latency_ms: float = 0.0
    estimated_tokens: int = 0
    error: str | None = None
    blocked_by_limit: bool = False


class RateLimitBudget:
    """Sliding-window local guard for RPM, TPM, and RPD before API calls."""

    def __init__(self, *, rpm: int = 10, tpm: int = 250_000, rpd: int = 20) -> None:
        self.rpm = max(0, rpm)
        self.tpm = max(0, tpm)
        self.rpd = max(0, rpd)
        self._requests_60s: deque[float] = deque()
        self._tokens_60s: deque[tuple[float, int]] = deque()
        self._day_key: str = self._current_day_key()
        self._daily_requests: int = 0

    @staticmethod
    def _current_day_key() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._requests_60s and self._requests_60s[0] <= cutoff:
            self._requests_60s.popleft()
        while self._tokens_60s and self._tokens_60s[0][0] <= cutoff:
            self._tokens_60s.popleft()

        today = self._current_day_key()
        if today != self._day_key:
            self._day_key = today
            self._daily_requests = 0

    def check(self, estimated_tokens: int = 500, *, now: float | None = None) -> RateLimitStatus:
        ts = time.monotonic() if now is None else now
        self._prune(ts)

        rpm_used = len(self._requests_60s)
        tpm_used = sum(t for _, t in self._tokens_60s)
        rpd_used = self._daily_requests

        if self.rpd <= 0 or rpd_used + 1 > self.rpd:
            return RateLimitStatus(
                allowed=False,
                reason=f"Daily limit reached ({rpd_used}/{self.rpd} RPD).",
                rpm_used=rpm_used,
                rpm_limit=self.rpm,
                tpm_used=tpm_used,
                tpm_limit=self.tpm,
                rpd_used=rpd_used,
                rpd_limit=self.rpd,
            )
        if self.rpm <= 0 or rpm_used + 1 > self.rpm:
            return RateLimitStatus(
                allowed=False,
                reason=f"Minute request limit reached ({rpm_used}/{self.rpm} RPM).",
                rpm_used=rpm_used,
                rpm_limit=self.rpm,
                tpm_used=tpm_used,
                tpm_limit=self.tpm,
                rpd_used=rpd_used,
                rpd_limit=self.rpd,
            )
        if self.tpm <= 0 or tpm_used + max(0, estimated_tokens) > self.tpm:
            return RateLimitStatus(
                allowed=False,
                reason=(
                    f"Minute token limit reached "
                    f"({tpm_used + estimated_tokens}/{self.tpm} TPM)."
                ),
                rpm_used=rpm_used,
                rpm_limit=self.rpm,
                tpm_used=tpm_used,
                tpm_limit=self.tpm,
                rpd_used=rpd_used,
                rpd_limit=self.rpd,
            )

        return RateLimitStatus(
            allowed=True,
            reason="OK",
            rpm_used=rpm_used,
            rpm_limit=self.rpm,
            tpm_used=tpm_used,
            tpm_limit=self.tpm,
            rpd_used=rpd_used,
            rpd_limit=self.rpd,
        )

    def record(self, actual_tokens: int, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        self._requests_60s.append(ts)
        self._tokens_60s.append((ts, max(0, actual_tokens)))
        self._daily_requests += 1


class GoogleGrounding:
    """Fast, rate-guarded wrapper for Google Search and Maps grounding."""

    def __init__(self, config: GroundingConfigDict | dict[str, Any] | None = None) -> None:
        cfg: dict[str, Any] = dict(config or {})

        env_file = cfg.get("env_file")
        load_dotenv_file(env_file)

        api_key_env = str(cfg.get("api_key_env", "GEMINI_API_KEY"))
        api_key = cfg.get("api_key")
        if not api_key:
            api_key = load_single_env(api_key_env)

        self.model: str = str(cfg.get("model", "gemini-2.5-flash-lite"))
        self.timeout_seconds: float = float(cfg.get("timeout_seconds", 20.0))
        self.temperature: float = float(cfg.get("temperature", 0.2))
        self.max_output_tokens: int = int(cfg.get("max_output_tokens", 1024))
        self.system_instruction: str | None = cfg.get("system_instruction")

        self.budget = RateLimitBudget(
            rpm=int(cfg.get("rpm_limit", 10)),
            tpm=int(cfg.get("tpm_limit", 250_000)),
            rpd=int(cfg.get("rpd_limit", 20)),
        )

        api_version = str(cfg.get("api_version", "v1beta"))

        client_factory = cfg.get("client_factory")
        if callable(client_factory):
            self._client = client_factory(str(api_key or ""))
        else:
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version=api_version),
            )

    def check_limits(self, prompt: str, *, extra_tokens: int = 400) -> RateLimitStatus:
        estimated = max(1, len(prompt) // 4) + extra_tokens
        return self.budget.check(estimated_tokens=estimated)

    @staticmethod
    def _extract_sources(response: Any) -> list[dict[str, str]]:
        sources: list[dict[str, str]] = []
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            meta = getattr(candidate, "grounding_metadata", None)
            chunks = getattr(meta, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                if web:
                    sources.append(
                        {
                            "type": "web",
                            "title": str(getattr(web, "title", "") or ""),
                            "uri": str(getattr(web, "uri", "") or ""),
                        }
                    )
                maps = getattr(chunk, "maps", None)
                if maps:
                    sources.append(
                        {
                            "type": "maps",
                            "title": str(getattr(maps, "title", "") or ""),
                            "uri": str(getattr(maps, "uri", "") or ""),
                        }
                    )
        return sources

    def _run_grounded(
        self,
        *,
        mode: str,
        prompt: str,
        tools: list[Any],
        tool_config: Any | None = None,
    ) -> GroundingResult:
        cleaned_prompt = (prompt or "").strip()
        if not cleaned_prompt:
            return GroundingResult(ok=False, mode=mode, text="", error="Prompt cannot be empty.")

        status = self.check_limits(cleaned_prompt)
        if not status.allowed:
            return GroundingResult(
                ok=False,
                mode=mode,
                text="",
                error=status.reason,
                blocked_by_limit=True,
            )

        start = time.perf_counter()
        try:
            config = types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                system_instruction=self.system_instruction,
                tools=tools,
                tool_config=tool_config,
            )
            response = self._client.models.generate_content(
                model=self.model,
                contents=cleaned_prompt,
                config=config,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            return GroundingResult(
                ok=False,
                mode=mode,
                text="",
                latency_ms=latency_ms,
                error=f"Grounding request failed: {exc}",
            )

        latency_ms = (time.perf_counter() - start) * 1000
        text = str(getattr(response, "text", "") or "")
        usage = getattr(response, "usage_metadata", None)
        actual_tokens = int(getattr(usage, "total_token_count", 0) or 0)
        if actual_tokens <= 0:
            actual_tokens = max(1, (len(cleaned_prompt) + len(text)) // 4)

        self.budget.record(actual_tokens)
        sources = self._extract_sources(response)

        return GroundingResult(
            ok=True,
            mode=mode,
            text=text,
            sources=sources,
            latency_ms=latency_ms,
            estimated_tokens=actual_tokens,
        )

    def search_grounding(self, query: str) -> GroundingResult:
        """Ground a query with real-time Google Search."""
        return self._run_grounded(
            mode="search",
            prompt=query,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )

    def maps_grounding(
        self,
        query: str,
        *,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> GroundingResult:
        """Ground a local business query with Google Maps."""
        tool_config: Any | None = None
        if latitude is not None and longitude is not None:
            tool_config = types.ToolConfig(
                retrieval_config=types.RetrievalConfig(
                    lat_lng=types.LatLng(latitude=latitude, longitude=longitude)
                )
            )
        return self._run_grounded(
            mode="maps",
            prompt=query,
            tools=[types.Tool(google_maps=types.GoogleMaps())],
            tool_config=tool_config,
        )


def load_single_env(name: str) -> str | None:
    import os

    val = os.environ.get(name)
    if val is None or not val.strip():
        return None
    return val.strip()