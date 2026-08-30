"""
CampusAgent FastAPI 服务入口

用法：
    1. 首次运行前安装依赖：pip install -e .
    2. 启动服务：python app.py
    3. 浏览器打开 http://127.0.0.1:8000 即可打开聊天页面
       http://127.0.0.1:8000/docs 在线测试接口

接口一览：
    POST   /chat                             发送消息（支持 session_id 多轮记忆）
    GET    /sessions/{session_id}/history    查询某会话历史
    DELETE /sessions/{session_id}            删除某会话
    GET    /health                           健康检查
"""
import logging
from pathlib import Path
import uvicorn
from campus_agent.settings import KB_INDEX_DIR
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from campus_agent.llm.client import chat_completion
from campus_agent.core.agent_engine import CampusAgent
from campus_agent.storage.memory_store import MemoryStore
from campus_agent.corpus_loader import load_faiss_store

logger = logging.getLogger(__name__)

# ========== 1. 创建 FastAPI 应用 ==========
app = FastAPI(
    title="CampusAgent API",
    description="校园智能 Agent 服务：课表查询 / 成绩计算 / 五邑大学校规检索 / 多轮记忆",
    version="0.1.0",
)

# 允许跨域（开发环境，后续对接外部前端）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["token", "authorization"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    """打开 8000 端口根路径即可看到在线聊天演示页面"""
    return (STATIC_DIR / "chat.html").read_text(encoding="utf-8")

# ========== 2. 全局单例 Agent（FAISS 索引只加载一次） ==========
def _ensure_kb_index() -> None:
    """开箱即用：知识库索引缺失且存在 docs/ 时，首次启动自动构建。

    - 构建失败仅告警，不阻塞 Web 服务启动（可稍后手动执行构建命令）；
    - 首次构建需联网下载 embedding 模型（默认走 hf-mirror 镜像），约 90MB。
    """
    index_file = Path(KB_INDEX_DIR) / "index.index"
    if index_file.exists():
        return
    docs_dir = Path(__file__).resolve().parent / "docs"
    if not docs_dir.is_dir():
        return
    logger.info("检测到知识库索引缺失，首次启动自动构建（需联网下载 embedding 模型）…")
    try:
        import asyncio

        from campus_agent.ingest import build_kb_directory, kb_save

        async def _auto_build():
            await build_kb_directory(docs_dir, append=False)
            await kb_save(KB_INDEX_DIR)

        asyncio.run(_auto_build())
        logger.info("知识库自动构建完成，可直接使用政策检索功能")
    except Exception as e:  # noqa: BLE001 - 构建失败不阻塞启动
        logger.warning(
            f"知识库自动构建失败（不影响启动）：{e}。可稍后手动执行："
            f"python -m campus_agent.ingest --build docs/ --save {KB_INDEX_DIR}"
        )


_ensure_kb_index()


def _load_kb_corpus() -> list:
    """加载知识库语料；索引缺失时优雅降级为空语料，不阻塞 Web 服务启动。"""
    try:
        _, corpus = load_faiss_store(KB_INDEX_DIR)
        return corpus
    except FileNotFoundError:
        logger.warning(
            f"知识库索引缺失（{KB_INDEX_DIR}），请先运行："
            f"python -m campus_agent.ingest --build docs/ --save {KB_INDEX_DIR}"
        )
        return []
    except Exception as e:  # noqa: BLE001 - 降级不冒泡
        logger.warning(f"知识库加载失败：{e}，将以空语料启动服务")
        return []

CORPUS = _load_kb_corpus()
# corpus_loader 返回 List[Dict]，而 CampusAgent 期望 List[Tuple[str, str]]，此处转换
CORPUS_TUPLES = [(d["content"], d["label"]) for d in CORPUS]

MEMORY = MemoryStore(max_window=20)
try:
    AGENT = CampusAgent(llm_func=chat_completion, corpus=CORPUS_TUPLES, memory=MEMORY)
except Exception as e:  # noqa: BLE001 - 保证 Web 服务可启动，/chat 端点再给出明确错误
    logger.exception(f"Agent 初始化失败：{e}")
    AGENT = None


# ========== 3. 请求 / 响应模型 ==========
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户消息")
    session_id: str = Field(default="", description="会话 ID，留空自动使用 default")


class ChatResponse(BaseModel):
    session_id: str
    reply: str


# ========== 4. 接口端点 ==========
@app.post("/chat", response_model=ChatResponse, summary="发送消息给 Agent")
async def chat(body: ChatRequest):
    sid = body.session_id.strip() or "default"
    if AGENT is None:
        raise HTTPException(
            status_code=503,
            detail="Agent 未就绪：请检查 .env 配置（DeepSeek Key）与知识库索引",
        )
    try:
        reply = await AGENT.run(body.message.strip(), session_id=sid)
    except Exception as e:
        logger.exception("Agent 执行失败")
        raise HTTPException(status_code=500, detail=f"Agent 执行失败：{e}")
    return ChatResponse(session_id=sid, reply=reply)


@app.get("/sessions/{session_id}/history", summary="查询会话历史")
async def get_history(session_id: str):
    try:
        messages = MEMORY.load_full_history(session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"session_id": session_id, "messages": messages}


@app.delete("/sessions/{session_id}", summary="删除整个会话")
async def delete_session(session_id: str):
    try:
        MEMORY.delete_session(session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"ok": True, "session_id": session_id}


@app.get("/health", summary="健康检查")
async def health():
    return {"status": "ok", "service": "CampusAgent API"}


# ========== 5. 入口：python app.py 一键启动 ==========
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
