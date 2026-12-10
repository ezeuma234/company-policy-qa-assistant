"""FastAPI application: GET /health and POST /ask (see API_CONTRACT)."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from .config import Settings, load_settings
from .ingest import load_policies
from .llm import LLMClient
from .qa import PolicyAssistant
from .retrieval import PolicyRetriever
from .service import handle_ask

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_qa")


def build_assistant(settings: Settings) -> PolicyAssistant:
    sections = load_policies(settings.policies_dir)
    retriever = PolicyRetriever(sections, top_docs=settings.top_docs)
    llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                    timeout=settings.llm_timeout, max_tokens=settings.llm_max_tokens)
    if not settings.llm_model:
        log.warning("LLM_MODEL is not set - /ask will return 500 until it is (see .env.example)")
    elif not settings.llm_api_key and "localhost" not in settings.llm_base_url \
            and "127.0.0.1" not in settings.llm_base_url:
        log.warning("LLM_API_KEY is empty - the provider will probably reject requests")
    log.info("Loaded %d sections from %d policy files", len(sections),
             len({s.doc_id for s in sections}))
    return PolicyAssistant(sections, retriever, llm, budget_seconds=settings.request_budget)


def create_app(assistant: PolicyAssistant | None = None) -> FastAPI:
    app = FastAPI(title="Company Policy Q&A Assistant", version="1.0.0")
    assistant = assistant or build_assistant(load_settings())

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    
    @app.post(
        "/ask",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "required": ["question"],
                            "properties": {
                                "question": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": 1000,
                                }
                            },
                            "example": {
                                "question": "How much paternity leave do I get?"
                            },
                        }
                    }
                },
            }
        },
    )
    async def ask(request: Request) -> JSONResponse:
        raw = await request.body()
        status, body = await run_in_threadpool(
            handle_ask, raw, assistant
        )
        return JSONResponse(content=body, status_code=status)

    return app


app = create_app()
