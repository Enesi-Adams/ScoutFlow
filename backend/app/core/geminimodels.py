from __future__ import annotations

import asyncio
import random
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from app.core.localdatabase import SQLiteLocal
from app.utilities import EnvLoadError, get_env_vars

DEFAULT_BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"

DEFAULT_GEMINI_MODELS_CONFIG: dict[str, dict[str, Any]] = {
    "gemini-2.5-flash-lite": {
        "rpm": 10,
        "tpm": 250_000,
        "rpd": 20,
        "concurrency": 3,
        "is_active": True,
    },
    "gemini-2.5-flash": {
        "rpm": 5,
        "tpm": 250_000,
        "rpd": 20,
        "concurrency": 2,
        "is_active": True,
    },
    "gemini-3.5-flash-lite": {
            "rpm": 15,
            "tpm": 250_000,
            "rpd": 500,
            "concurrency": 2,
            "is_active": True,
           
        },
        "gemini-3.1-flash-lite": {
                    "rpm": 15,
                    "tpm": 250_000,
                    "rpd": 500,
                    "concurrency": 2,
                    "is_active": True,
                   
                },
}



class AllModelsExhaustedError(RuntimeError):
    """Raised when no Gemini model can serve a request due to limits or cooldowns."""


@dataclass
class LLMResponse:
    ok: bool
    text: str
    model: str | None = None
    tokens_used: int = 0
    exhausted: bool = False
    error: str | None = None
    attempts: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMManagement:
    """Async Gemini model manager with per-model limits, fallback, and SQLite UTC state."""

    COMPONENT_ID = "LLMManagement"

    def __init__(
        self,
        models_config: dict[str, dict[str, Any]] | None = None,
        *,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        env_file: Path | str | None = None,
        api_version: str = "v1beta",
        global_concurrency: int = 10,
        db_path: Path | str | None = None,
        state_collection: str = "gemini_model_state",
        client_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        resolved_env = Path(env_file) if env_file is not None else DEFAULT_BACKEND_ENV
        self.google_key = api_key
        if not self.google_key:
            try:
                self.google_key = get_env_vars(
                    api_key_env,
                    required=False,
                    env_file=resolved_env,
                )
            except EnvLoadError:
                self.google_key = None

        self.api_version = api_version
        if callable(client_factory):
            self.google_client = client_factory(str(self.google_key or ""), api_version)
        elif self.google_key:
            self.google_client = genai.Client(
                api_key=self.google_key,
                http_options=types.HttpOptions(api_version=api_version),
            )
        else:
            self.google_client = None

        self.global_semaphore = asyncio.Semaphore(max(1, global_concurrency))
        self._state_store = SQLiteLocal(state_collection, db_path=db_path)
        self._state_lock = asyncio.Lock()

        raw_models = models_config if models_config is not None else DEFAULT_GEMINI_MODELS_CONFIG
        self.models_config: dict[str, dict[str, Any]] = {}
        self._req_windows: dict[str, deque[float]] = {}
        self._tok_windows: dict[str, deque[tuple[float, int]]] = {}

        for model_name, cfg in raw_models.items():
            self.models_config[model_name] = {
                "provider": "google",
                "rpm": int(cfg.get("rpm", 10)),
                "tpm": int(cfg.get("tpm", 250_000)),
                "rpd": int(cfg.get("rpd", 20)),
                "rpd_used": 0,
                "day_key": self._current_utc_day(),
                "is_active": bool(cfg.get("is_active", self.google_client is not None)),
                "cooldown_until": 0.0,
                "semaphore": asyncio.Semaphore(max(1, int(cfg.get("concurrency", 2)))),
            }
            self._req_windows[model_name] = deque()
            self._tok_windows[model_name] = deque()

        self._load_persisted_state()

    @staticmethod
    def _current_utc_day() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    def _load_persisted_state(self) -> None:
        today = self._current_utc_day()
        docs = self._state_store.pull_data()
        for doc in docs:
            model_name = doc.get("model")
            if model_name not in self.models_config:
                continue
            if doc.get("day_key") == today:
                self.models_config[model_name]["rpd_used"] = int(doc.get("rpd_used", 0))
                self.models_config[model_name]["cooldown_until"] = float(
                    doc.get("cooldown_until", 0.0)
                )
            else:
                self.models_config[model_name]["rpd_used"] = 0
                self.models_config[model_name]["cooldown_until"] = 0.0
            if "is_active" in doc and self.google_client is not None:
                self.models_config[model_name]["is_active"] = bool(doc["is_active"])

    def _persist_model_state(self, model_name: str) -> None:
        cfg = self.models_config[model_name]
        self._state_store.save_data(
            {
                "_id": f"gemini:{model_name}",
                "model": model_name,
                "day_key": cfg["day_key"],
                "rpd_used": cfg["rpd_used"],
                "cooldown_until": cfg["cooldown_until"],
                "is_active": cfg["is_active"],
            }
        )

    def _prune_windows_and_rollover(self, model_name: str, now_mono: float) -> None:
        cfg = self.models_config[model_name]
        today = self._current_utc_day()
        if cfg["day_key"] != today:
            cfg["day_key"] = today
            cfg["rpd_used"] = 0
            cfg["cooldown_until"] = 0.0
            self._persist_model_state(model_name)

        cutoff = now_mono - 60.0
        reqs = self._req_windows[model_name]
        toks = self._tok_windows[model_name]
        while reqs and reqs[0] <= cutoff:
            reqs.popleft()
        while toks and toks[0][0] <= cutoff:
            toks.popleft()

    def can_use_model(
        self,
        model_name: str,
        *,
        estimated_tokens: int = 500,
        now_mono: float | None = None,
        now_epoch: float | None = None,
    ) -> tuple[bool, str]:
        if model_name not in self.models_config:
            return False, "unknown_model"
        cfg = self.models_config[model_name]
        if not cfg["is_active"]:
            return False, "inactive"

        mono = time.monotonic() if now_mono is None else now_mono
        epoch = time.time() if now_epoch is None else now_epoch
        self._prune_windows_and_rollover(model_name, mono)

        if cfg["cooldown_until"] > epoch:
            return False, "cooldown"
        if cfg["rpd"] <= 0 or cfg["rpd_used"] + 1 > cfg["rpd"]:
            return False, "rpd_exhausted"

        rpm_used = len(self._req_windows[model_name])
        if cfg["rpm"] <= 0 or rpm_used + 1 > cfg["rpm"]:
            return False, "rpm_exhausted"

        tpm_used = sum(t for _, t in self._tok_windows[model_name])
        if cfg["tpm"] <= 0 or tpm_used + max(0, estimated_tokens) > cfg["tpm"]:
            return False, "tpm_exhausted"

        return True, "ok"

    def select_available_model(
        self,
        preferred_model: str,
        *,
        secondary_model: str | None = None,
        estimated_tokens: int = 500,
    ) -> str | None:
        order: list[str] = [preferred_model]
        if secondary_model and secondary_model not in order:
            order.append(secondary_model)
        for name in self.models_config:
            if name not in order:
                order.append(name)

        for candidate in order:
            ok, _ = self.can_use_model(candidate, estimated_tokens=estimated_tokens)
            if ok:
                return candidate
        return None

    async def check_ai_health(self) -> bool:
        if not self.google_client:
            for cfg in self.models_config.values():
                cfg["is_active"] = False
            return False

        any_healthy = False
        for model_name, cfg in self.models_config.items():
            try:
                await asyncio.to_thread(self.google_client.models.get, model=model_name)
                cfg["is_active"] = True
                any_healthy = True
            except Exception:
                cfg["is_active"] = False
            self._persist_model_state(model_name)
        return any_healthy

    @staticmethod
    def _parse_rate_limit_error(err: Exception) -> tuple[bool, int]:
        err_msg = str(err).lower()
        status_code = getattr(err, "status_code", getattr(err, "code", None))
        is_rl = (
            status_code == 429
            or "429" in err_msg
            or "rate limit" in err_msg
            or "too many requests" in err_msg
            or "resource_exhausted" in err_msg
            or "resource exhausted" in err_msg
        )
        if not is_rl:
            return False, 0

        match = re.search(r"(?:retry after|wait|in)\s+(\d+(?:\.\d+)?)", err_msg)
        if match:
            try:
                return True, max(1, int(float(match.group(1))))
            except ValueError:
                pass
        return True, 60

    def _record_usage(self, model_name: str, tokens_used: int) -> None:
        mono = time.monotonic()
        self._prune_windows_and_rollover(model_name, mono)
        cfg = self.models_config[model_name]
        self._req_windows[model_name].append(mono)
        self._tok_windows[model_name].append((mono, max(0, tokens_used)))
        cfg["rpd_used"] += 1
        self._persist_model_state(model_name)

    async def generate_response_result(
        self,
        user_message: str,
        model: str,
        *,
        temperature: float = 0.7,
        secondary_model: str | None = None,
        timeout_seconds: float = 60.0,
        estimated_tokens: int = 500,
    ) -> LLMResponse:
        if model not in self.models_config:
            raise ValueError(f"Requested primary model '{model}' is not configured.")
        if secondary_model and secondary_model not in self.models_config:
            raise ValueError(f"Requested secondary model '{secondary_model}' is not configured.")
        if not self.google_client:
            return LLMResponse(
                ok=False,
                text="",
                error="Google GenAI client is not initialized (missing GEMINI_API_KEY).",
            )

        start_time = time.monotonic()
        attempts = 0

        async with self.global_semaphore:
            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= timeout_seconds:
                    return LLMResponse(
                        ok=False,
                        text="",
                        error=f"Timed out after {timeout_seconds:.1f}s waiting for Gemini slot.",
                        attempts=attempts,
                    )

                chosen = self.select_available_model(
                    model,
                    secondary_model=secondary_model,
                    estimated_tokens=estimated_tokens,
                )

                if chosen is None:
                    now_epoch = time.time()
                    active_cooling = [
                        cfg["cooldown_until"] - now_epoch
                        for cfg in self.models_config.values()
                        if cfg["is_active"] and cfg["cooldown_until"] > now_epoch
                    ]
                    if active_cooling:
                        min_wait = max(0.05, min(active_cooling)) + random.uniform(0.1, 0.5)
                        if elapsed + min_wait < timeout_seconds:
                            await asyncio.sleep(min_wait)
                            continue

                    return LLMResponse(
                        ok=False,
                        text="",
                        exhausted=True,
                        attempts=attempts,
                        error=(
                            f"All Gemini model limits exhausted or cooling for UTC "
                            f"{self._current_utc_day()}."
                        ),
                    )

                cfg = self.models_config[chosen]
                async with cfg["semaphore"]:
                    ok, _ = self.can_use_model(chosen, estimated_tokens=estimated_tokens)
                    if not ok:
                        continue

                    attempts += 1
                    try:
                        response = await asyncio.to_thread(
                            self.google_client.models.generate_content,
                            model=chosen,
                            contents=user_message,
                            config=types.GenerateContentConfig(temperature=temperature),
                        )
                    except Exception as api_err:
                        is_rl, retry_after = self._parse_rate_limit_error(api_err)
                        if is_rl:
                            cfg["cooldown_until"] = time.time() + retry_after
                            self._persist_model_state(chosen)
                            continue
                        return LLMResponse(
                            ok=False,
                            text="",
                            model=chosen,
                            attempts=attempts,
                            error=f"Gemini request failed on '{chosen}': {api_err}",
                        )

                    text = str(getattr(response, "text", "") or "")
                    usage = getattr(response, "usage_metadata", None)
                    tokens_used = int(getattr(usage, "total_token_count", 0) or 0)
                    if tokens_used <= 0:
                        tokens_used = max(1, (len(user_message) + len(text)) // 4)

                    self._record_usage(chosen, tokens_used)
                    return LLMResponse(
                        ok=True,
                        text=text,
                        model=chosen,
                        tokens_used=tokens_used,
                        attempts=attempts,
                    )

    async def generate_response(
        self,
        user_message: str,
        model: str,
        temperature: float = 0.7,
        secondary_model: str | None = None,
        timeout_seconds: float = 60.0,
        *,
        raise_on_exhausted: bool = False,
    ) -> str:
        res = await self.generate_response_result(
            user_message=user_message,
            model=model,
            temperature=temperature,
            secondary_model=secondary_model,
            timeout_seconds=timeout_seconds,
        )
        if res.ok:
            return res.text
        if res.exhausted and raise_on_exhausted:
            raise AllModelsExhaustedError(res.error or "All Gemini models exhausted.")
        return res.text