"""
全局配置模块
    - 所有环境变量统一读取、校验、导出
    - 业务模块一律从本模块导入配置，禁止再直接调用 os.getenv
"""
from typing import Tuple
from pathlib import Path
import os
from dotenv import load_dotenv
from pydantic import BaseModel, field_validator, Field

# 项目根目录：src/campus_agent/settings.py -> parents[0]=campus_agent, [1]=src, [2]=项目根
BASE_DIR = Path(__file__).resolve().parents[2]

# 加载项目根目录 .env（存在则加载；缺失不报错，走内置默认值，保证全新 clone 开箱即用）
load_dotenv(BASE_DIR / ".env")


class AppConfig(BaseModel):
    """应用完整配置实体，从.env读取，做类型转换与校验"""
    # -------- LLM Deepseek --------
    api_key: str
    base_url: str
    model_id: str = Field(default="")
    timeout: int = Field(default=120)

    # -------- Agent运行参数 --------
    max_tool_call_round: int = Field(default=3)
    llm_request_retry_times: int = Field(default=2)
    request_timeout: int = Field(default=30)
    default_temperature: float = Field(default=0.1)
    max_reflect_round: int = Field(default=2)

    # -------- RAG知识库 --------
    kb_embed_model: str = Field(default="all-MiniLM-L6-v2")
    kb_chunk_size: int = Field(default=500)
    kb_chunk_overlap: int = Field(default=50)
    kb_index_dir: str = Field(default_factory=lambda: str(BASE_DIR / "kb_store26"))
    kb_top_k: int = Field(default=8)
    kb_supported_suffixes: Tuple[str, ...] = (".txt", ".pdf", ".docx")

    # -------- MySQL数据库 --------
    mysql_host: str = Field(default="127.0.0.1")
    mysql_user: str = Field(default="root")
    mysql_password: str = Field(default="")
    mysql_port: int = Field(default=3306)
    mysql_db_name: str = Field(default="")
    mysql_charset: str = Field(default="utf8mb4")

    @field_validator("api_key")
    @classmethod
    def check_api_key(cls, v: str):
        """允许为空字符串，由main调用方做强制校验"""
        return v.strip()

    @field_validator("base_url")
    @classmethod
    def check_base_url(cls, v: str):
        v = v.strip().rstrip("/")
        if not v:
            raise ValueError("base_url不能为空")
        return v

    @property
    def kb_index_path(self) -> Path:
        """直接返回Path对象，方便文件IO操作"""
        return Path(self.kb_index_dir)


# 构建全局单例配置对象
app_config = AppConfig.model_validate({
    # LLM
    "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
    "base_url": os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions"),
    "model_id": os.getenv("DEEPSEEK_MODEL", ""),
    "timeout": int(os.getenv("DEEPSEEK_TIMEOUT", "120")),

    # Agent
    "max_tool_call_round": int(os.getenv("MAX_TOOL_CALL_ROUND", "3")),
    "llm_request_retry_times": int(os.getenv("LLM_REQUEST_RETRY_TIMES", "2")),
    "request_timeout": int(os.getenv("REQUEST_TIMEOUT", "30")),
    "default_temperature": float(os.getenv("DEFAULT_TEMPERATURE", "0.1")),
    "max_reflect_round": int(os.getenv("MAX_REFLECT_ROUND", "2")),

    # RAG
    "kb_embed_model": os.getenv("KB_EMBED_MODEL", "all-MiniLM-L6-v2"),
    "kb_chunk_size": int(os.getenv("KB_CHUNK_SIZE", "500")),
    "kb_chunk_overlap": int(os.getenv("KB_CHUNK_OVERLAP", "50")),
    "kb_index_dir": os.getenv("KB_INDEX_DIR", str(BASE_DIR / "kb_store26")),
    "kb_top_k": int(os.getenv("KB_TOP_K", "8")),

    # MySQL
    "mysql_host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "mysql_user": os.getenv("MYSQL_USER", "root"),
    "mysql_password": os.getenv("MYSQL_PASSWORD", ""),
    "mysql_port": int(os.getenv("MYSQL_PORT", "3306")),
    "mysql_db_name": os.getenv("MYSQL_DB_NAME", ""),
    "mysql_charset": os.getenv("MYSQL_CHARSET", "utf8mb4"),
})


# ========== 兼容导出（可选，旧代码迁移用，新代码直接用app_config） ==========
# LLM
LLM_API_KEY = app_config.api_key
LLM_BASE_URL = app_config.base_url
LLM_MODEL_ID = app_config.model_id
LLM_TIMEOUT = app_config.timeout

# Agent
MAX_TOOL_CALL_ROUND = app_config.max_tool_call_round
LLM_REQUEST_RETRY_TIMES = app_config.llm_request_retry_times
REQUEST_TIMEOUT = app_config.request_timeout
DEFAULT_TEMPERATURE = app_config.default_temperature
MAX_REFLECT_ROUND = app_config.max_reflect_round

# RAG
KB_EMBED_MODEL = app_config.kb_embed_model
KB_CHUNK_SIZE = app_config.kb_chunk_size
KB_CHUNK_OVERLAP = app_config.kb_chunk_overlap
KB_INDEX_DIR = app_config.kb_index_dir
KB_TOP_K = app_config.kb_top_k
KB_SUPPORTED_SUFFIXES = app_config.kb_supported_suffixes

# MySQL
MYSQL_HOST = app_config.mysql_host
MYSQL_USER = app_config.mysql_user
MYSQL_PASSWORD = app_config.mysql_password
MYSQL_PORT = app_config.mysql_port
MYSQL_DB_NAME = app_config.mysql_db_name
MYSQL_CHARSET = app_config.mysql_charset