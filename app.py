"""Production entrypoint: uvicorn app:app. Legacy implementation remains in src."""
import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from campus_agent.pro.llm import LLM
from campus_agent.pro.memory import Memory
from campus_agent.pro.orchestrator import Orchestrator
from campus_agent.pro.retrieval import ChromaStore
from campus_agent.pro.skills import Skills

ROOT = Path(__file__).parent
load_dotenv(ROOT / '.env')

@asynccontextmanager
async def lifespan(app):
    from redis.asyncio import Redis
    redis = Redis.from_url(os.getenv('REDIS_URL', 'redis://localhost:6379/0'), decode_responses=True)
    try:
        await redis.ping()
        store = await asyncio.to_thread(ChromaStore)
        await store.ingest([(p.name, p.read_text(encoding='utf-8-sig')) for p in (ROOT / 'docs').glob('*.txt')])
        llm = LLM()
        app.state.orchestrator = Orchestrator(llm, store, Memory(redis, store, llm), Skills(ROOT / 'skills'))
        app.state.redis = redis
        yield
    finally:
        await redis.aclose()

app = FastAPI(title='CampusAgent Pro', version='0.2.0', lifespan=lifespan)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), pattern=r'^[a-zA-Z0-9_-]{1,80}$')

@app.get('/', response_class=HTMLResponse)
async def index():
    return (ROOT / 'static' / 'chat.html').read_text(encoding='utf-8')

@app.get('/health')
async def health(request: Request):
    await request.app.state.redis.ping()
    return {'status': 'ok', 'llm_configured': bool(os.getenv('LLM_API_KEY'))}

@app.post('/chat')
async def chat(body: ChatRequest, request: Request):
    # This deployment is a single-owner demo. Require a server-configured token;
    # never trust arbitrary user_id fields as authentication.
    token = os.getenv('APP_API_TOKEN')
    if not token or request.headers.get('authorization') != 'Bearer ' + token:
        raise HTTPException(401, 'Configure APP_API_TOKEN and send Bearer token')
    try:
        return await request.app.state.orchestrator.run(body.message, 'demo-owner', body.session_id)
    except Exception:
        raise HTTPException(503, 'Model or storage unavailable; check server configuration') from None
