-- ============================================================
-- CampusAgent 对话记忆存储 · 建表脚本
-- 使用前先创建数据库：
--     CREATE DATABASE IF NOT EXISTS campus_qa_db DEFAULT CHARSET utf8mb4;
-- 然后：mysql -uroot -p campus_qa_db < schema.sql
-- ============================================================

-- 1. 会话表：一个 session 对应一段连续对话（1个用户可有多个会话）
CREATE TABLE IF NOT EXISTS conversations (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    session_id   VARCHAR(64)  NOT NULL UNIQUE COMMENT '业务侧会话ID，如 user_001',
    title        VARCHAR(255) NOT NULL DEFAULT '' COMMENT '会话标题（预留）',
    created_at   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    KEY idx_updated (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话会话表';

-- 2. 消息表：每条消息一行，构成"上下文窗口"的数据源
CREATE TABLE IF NOT EXISTS messages (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    conversation_id INT          NOT NULL COMMENT '外键 -> conversations.id',
    role            VARCHAR(16)  NOT NULL COMMENT 'system/user/assistant/tool',
    content         TEXT         NOT NULL COMMENT '消息正文（长文本用 TEXT）',
    tool_name       VARCHAR(64)  DEFAULT NULL COMMENT '若为工具调用，记录工具名',
    tool_result     TEXT         DEFAULT NULL COMMENT '工具执行结果（预留）',
    created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_conversation (conversation_id, id),
    CONSTRAINT fk_messages_conv FOREIGN KEY (conversation_id)
        REFERENCES conversations (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话消息表';