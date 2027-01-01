from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings
from app.core.geminimodels import DEFAULT_GEMINI_MODELS_CONFIG, LLMManagement
from app.routes.health import router as health_router


class LLMDebugRequest(BaseModel):
    prompt: str
    model: str = "gemini-2.5-flash-lite"
    secondary_model: str | None = "gemini-2.5-flash"
    temperature: float = 0.4


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name)
    app.include_router(health_router)

    llm_manager = LLMManagement(models_config=DEFAULT_GEMINI_MODELS_CONFIG)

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

    return app


app = create_app()