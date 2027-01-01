from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.geminimodels import AllModelsExhaustedError, LLMManagement


class FakeModelsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def get(self, model: str) -> dict[str, str]:
        return {"name": model}

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append(model)
        return self._handler(model, contents, config)


class FakeGenAIClient:
    def __init__(self, handler: Any) -> None:
        self.models = FakeModelsAPI(handler)


def _resp(text: str, total_tokens: int = 100) -> Any:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(total_token_count=total_tokens),
    )


@pytest.mark.asyncio
async def test_fallback_when_primary_rpd_exhausted(tmp_path: Path) -> None:
    fake = FakeGenAIClient(lambda model, prompt, cfg: _resp(f"from:{model}", 50))
    mgr = LLMManagement(
        models_config={
            "gemini-2.5-flash-lite": {"rpm": 10, "tpm": 100_000, "rpd": 1, "is_active": True},
            "gemini-2.5-flash": {"rpm": 10, "tpm": 100_000, "rpd": 5, "is_active": True},
        },
        api_key="test-key",
        db_path=tmp_path / "llm.db",
        client_factory=lambda key, ver: fake,
    )

    first = await mgr.generate_response_result("hi", "gemini-2.5-flash-lite")
    second = await mgr.generate_response_result("hi again", "gemini-2.5-flash-lite")

    assert first.ok is True
    assert first.model == "gemini-2.5-flash-lite"
    assert second.ok is True
    assert second.model == "gemini-2.5-flash"


@pytest.mark.asyncio
async def test_all_models_exhausted_returns_status_and_optional_raise(tmp_path: Path) -> None:
    fake = FakeGenAIClient(lambda model, prompt, cfg: _resp("ok", 10))
    mgr = LLMManagement(
        models_config={
            "gemini-2.5-flash-lite": {"rpm": 10, "tpm": 100_000, "rpd": 1, "is_active": True},
        },
        api_key="test-key",
        db_path=tmp_path / "llm.db",
        client_factory=lambda key, ver: fake,
    )

    await mgr.generate_response("one", "gemini-2.5-flash-lite")
    exhausted = await mgr.generate_response_result("two", "gemini-2.5-flash-lite")
    assert exhausted.ok is False
    assert exhausted.exhausted is True

    with pytest.raises(AllModelsExhaustedError):
        await mgr.generate_response(
            "three",
            "gemini-2.5-flash-lite",
            raise_on_exhausted=True,
        )


@pytest.mark.asyncio
async def test_sqlite_persists_rpd_and_resets_on_new_utc_day(tmp_path: Path) -> None:
    db_file = tmp_path / "llm.db"
    fake = FakeGenAIClient(lambda model, prompt, cfg: _resp("ok", 25))
    cfg = {
        "gemini-2.5-flash-lite": {"rpm": 10, "tpm": 100_000, "rpd": 2, "is_active": True},
    }

    mgr1 = LLMManagement(cfg, api_key="test-key", db_path=db_file, client_factory=lambda k, v: fake)
    await mgr1.generate_response("call 1", "gemini-2.5-flash-lite")

    mgr2 = LLMManagement(cfg, api_key="test-key", db_path=db_file, client_factory=lambda k, v: fake)
    assert mgr2.models_config["gemini-2.5-flash-lite"]["rpd_used"] == 1

    mgr2.models_config["gemini-2.5-flash-lite"]["day_key"] = "1999-01-01"
    ok, reason = mgr2.can_use_model("gemini-2.5-flash-lite")
    assert ok is True
    assert reason == "ok"
    assert mgr2.models_config["gemini-2.5-flash-lite"]["rpd_used"] == 0


@pytest.mark.asyncio
async def test_429_triggers_cooldown_and_falls_back(tmp_path: Path) -> None:
    def handler(model: str, prompt: str, cfg: Any) -> Any:
        if model == "gemini-2.5-flash-lite":
            raise RuntimeError("429 RESOURCE_EXHAUSTED retry after 30")
        return _resp("fallback-ok", 40)

    fake = FakeGenAIClient(handler)
    mgr = LLMManagement(
        models_config={
            "gemini-2.5-flash-lite": {"rpm": 10, "tpm": 100_000, "rpd": 10, "is_active": True},
            "gemini-2.5-flash": {"rpm": 10, "tpm": 100_000, "rpd": 10, "is_active": True},
        },
        api_key="test-key",
        db_path=tmp_path / "llm.db",
        client_factory=lambda key, ver: fake,
    )

    res = await mgr.generate_response_result("test", "gemini-2.5-flash-lite")
    assert res.ok is True
    assert res.model == "gemini-2.5-flash"
    assert mgr.models_config["gemini-2.5-flash-lite"]["cooldown_until"] > 0