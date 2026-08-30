"""
基于 MySQL 的多轮对话记忆存储（pymysql 同步版，入门友好）

设计说明（面试可讲）：
    - conversations / messages 两张表：messages 用 conversation_id 外键关联，
      每条消息一行，天然支持"多用户多会话" 1:N
    - 上下文窗口：load_window 按 id 倒序取最近 max_window 条，再反转为正序，
      等价于"滑动窗口截断"，避免对话无限变长带来的 token 开销
    - 优雅降级：启动时探测 MySQL 是否可用（未配置 / 连不上 / 表不存在），
      不可用则自动降级为进程内存存储。接口完全一致，业务代码无感知；
      适合本地演示、面试跑通；生产环境配置好 MySQL 后自动使用持久化。
"""
from typing import List, Dict, Optional, Any
from datetime import datetime

import pymysql
from pymysql.cursors import DictCursor

from campus_agent.settings import (
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_DB_NAME,
    MYSQL_CHARSET,
)
from campus_agent.utils.logger_config import logger

# LLM 对话中的角色白名单，防止脏数据直接进 history_chat
_VALID_ROLES = {"system", "user", "assistant", "tool"}


class MemoryStore:
    """会话级上下文持久化存储。

    用法：
        store = MemoryStore(max_window=20)
        store.append_message("session_01", "user", "你好")
        history = store.load_window("session_01")   # -> [{"role":..., "content":...}, ...]

    参数：
        fallback_to_memory: MySQL 不可用时是否自动降级为内存存储（默认 True）。
                            设为 False 时，MySQL 不可用会直接抛异常（严格模式）。
    """

    def __init__(self, max_window: int = 20, fallback_to_memory: bool = True):
        self.max_window = max_window
        self._fallback_to_memory = fallback_to_memory
        # 内存存储：{session_id: [messages...]}，降级模式使用
        self._mem: Dict[str, List[Dict[str, Any]]] = {}
        # 启动探测：MySQL 是否可用
        self._mysql_ok = self._probe_mysql()
        if not self._mysql_ok:
            if self._fallback_to_memory:
                logger.warning(
                    "MySQL 不可用，已自动降级为【进程内存存储】（重启后数据丢失）。"
                    "如需持久化，请按 schema.sql 初始化数据库后重启。"
                )
            else:
                raise RuntimeError(
                    "MySQL 不可用（fallback_to_memory=False），请检查数据库配置与 schema.sql 初始化"
                )

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _probe_mysql(self) -> bool:
        """检查 MySQL 是否可用：未配置 / 连不上 / 缺表 都视为不可用。"""
        if not MYSQL_DB_NAME:
            return False
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1 FROM conversations LIMIT 1")
            return True
        except Exception as e:  # noqa: BLE001 - 探测失败即降级，不冒泡
            logger.warning(f"MySQL 探测失败（{e}）")
            return False

    def _connect(self):
        """创建数据库连接。每次操作一个短连接，简单安全，避免多线程共享连接问题。"""
        return pymysql.connect(
            host=MYSQL_HOST,
            port=MYSQL_PORT,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=MYSQL_DB_NAME,
            charset=MYSQL_CHARSET,
            cursorclass=DictCursor,
            autocommit=True,
        )

    def _raise_if_disabled(self) -> None:
        if not MYSQL_DB_NAME:
            raise RuntimeError(
                "MySQL 未配置：请在 .env 中设置 MYSQL_DB_NAME（数据库名不能为空）"
            )

    # ------------------------------------------------------------------
    # 核心 API（对外接口：MySQL 与内存分支二选一，调用方无感知）
    # ------------------------------------------------------------------
    def ensure_session(self, session_id: str) -> int:
        """根据业务侧 session_id 获取 conversation_id；不存在则自动创建。

        幂等操作：同一个 session_id 永远映射到同一条 conversations 记录，
        这是"继续上一轮对话"的关键。
        """
        if not self._mysql_ok:
            return hash(session_id)  # 内存模式无外键概念，返回占位 id
        self._raise_if_disabled()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM conversations WHERE session_id = %s", (session_id,)
            )
            row = cur.fetchone()
            if row:
                return row["id"]

            cur.execute(
                "INSERT INTO conversations (session_id) VALUES (%s)", (session_id,)
            )
            return cur.lastrowid

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_result: Optional[str] = None,
    ) -> None:
        """写入一条消息；role 白名单校验，tool 消息可附加工具名与结果。"""
        if role not in _VALID_ROLES:
            raise ValueError(f"非法 role: {role!r}，允许值: {sorted(_VALID_ROLES)}")

        if not self._mysql_ok:
            entry: Dict[str, Any] = {
                "role": role,
                "content": content,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            if tool_name is not None:
                entry["tool_name"] = tool_name
            if tool_result is not None:
                entry["tool_result"] = tool_result
            self._mem.setdefault(session_id, []).append(entry)
            logger.debug(f"[记忆-内存] session={session_id} 写入 {role}: {content[:50]}")
            return

        cid = self.ensure_session(session_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO messages (conversation_id, role, content, tool_name, tool_result) "
                "VALUES (%s, %s, %s, %s, %s)",
                (cid, role, content, tool_name, tool_result),
            )
        logger.debug(f"[记忆] session={session_id} 写入 {role}: {content[:50]}")

    def load_window(self, session_id: str) -> List[Dict[str, str]]:
        """读取最近 max_window 条消息，返回可直接拼到 full_message 的列表。

        - 只取 role / content 两列：与 LLM 的 messages 结构一一对应
        - 内部倒序 LIMIT 再正序返回：保证窗口内时间顺序正确
        """
        if not self._mysql_ok:
            rows = self._mem.get(session_id, [])[-self.max_window :]
            return [{"role": r["role"], "content": r["content"]} for r in rows]

        self._raise_if_disabled()
        cid = self.ensure_session(session_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages "
                "WHERE conversation_id = %s ORDER BY id DESC LIMIT %s",
                (cid, self.max_window),
            )
            rows = cur.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def load_full_history(
        self, session_id: str
    ) -> List[Dict[str, str]]:
        """读取全量历史（不限窗口），主要用于调试/审计。"""
        if not self._mysql_ok:
            return list(self._mem.get(session_id, []))

        self._raise_if_disabled()
        cid = self.ensure_session(session_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT role, content, tool_name, tool_result, created_at "
                "FROM messages WHERE conversation_id = %s ORDER BY id ASC",
                (cid,),
            )
            return cur.fetchall()

    def clear_session(self, session_id: str) -> None:
        """清空指定会话的全部消息（保留 conversations 记录）。"""
        if not self._mysql_ok:
            self._mem[session_id] = []
            return

        self._raise_if_disabled()
        cid = self.ensure_session(session_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM messages WHERE conversation_id = %s", (cid,))

    def delete_session(self, session_id: str) -> None:
        """删除整个会话（messages + conversations 记录）。"""
        if not self._mysql_ok:
            self._mem.pop(session_id, None)
            return

        self._raise_if_disabled()
        cid = self.ensure_session(session_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM messages WHERE conversation_id = %s", (cid,))
            cur.execute("DELETE FROM conversations WHERE id = %s", (cid,))