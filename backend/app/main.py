from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings
from app.core.geminimodels import DEFAULT_GEMINI_MODELS_CONFIG, LLMManagement
from app.core.scheduler import TaskScheduler
from app.routes.health import router as health_router

scheduler = TaskScheduler()
llm_manager = LLMManagement(models_config=DEFAULT_GEMINI_MODELS_CONFIG)


class LLMDebugRequest(BaseModel):
    prompt: str
    model: str = "gemini-2.5-flash-lite"
    secondary_model: str | None = "gemini-2.5-flash"
    temperature: float = 0.4


async def check_llm_quota_job() -> None:
    _ = llm_manager.select_available_model("gemini-2.5-flash-lite")


async def poll_leads_job() -> None:
    # Placeholder until Geoapify / lead-discovery pipeline is wired in
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    scheduler.add_job("llm_quota_check", check_llm_quota_job, seconds=20, replace=True)
    scheduler.add_job("poll_leads", poll_leads_job, seconds=30, replace=True)
    scheduler.add_job("digest_flush", poll_leads_job, minutes=5, replace=True)

    await scheduler.start()
    try:
        yield
    finally:
        await scheduler.stop()


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.include_router(health_router)

    @app.post("/debug/llm")
    async def debug_llm(req: LLMDebugRequest) -> dict:
        res = await llm_manager.generate_response_result(
            user_message=req.prompt,
            model=req.model,
            secondary_model=req.secondary_model,
            temperature=req.temperature,
        )
        return {
            "ok": res.ok,
            "exhausted": res.exhausted,
            "model": res.model,
            "tokens_used": res.tokens_used,
            "attempts": res.attempts,
            "text": res.text,
            "error": res.error,
        }

    @app.get("/debug/llm/status")
    async def debug_llm_status() -> dict:
        return {
            name: {
                "is_active": cfg["is_active"],
                "day_key": cfg["day_key"],
                "rpd_used": cfg["rpd_used"],
                "rpd": cfg["rpd"],
                "rpm": cfg["rpm"],
                "tpm": cfg["tpm"],
                "cooldown_until": cfg["cooldown_until"],
            }
            for name, cfg in llm_manager.models_config.items()
        }

    @app.get("/debug/scheduler")
    async def debug_scheduler() -> dict:
        return scheduler.status()

    return app


app = create_app()