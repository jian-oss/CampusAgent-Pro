# CampusAgent Pro

基于 LLM 的校园访客知识库问答平台。Python / FastAPI / Claude 或 DeepSeek Compatible API / Redis / ChromaDB / Docker。

本项目基于 [wujunyang1-arh/CampusAgent](https://github.com/wujunyang1-arh/CampusAgent)（上游提交 `35accab`）改造，保留原始 Git 历史与 MIT 许可证。原 FAISS/MySQL 工具调用实现保留在 `src/campus_agent` 中；当前服务使用 `src/campus_agent/pro`。

## 能力与实现

| 能力 | 实现 |
|---|---|
| 细粒度意图 | Few-shot LLM、中文多语言 Embedding、关键词三路融合；按可用通道重新分配权重；返回分数、实体和命中领域。分数未做概率校准 |
| 意图触发 RAG | 学习/餐饮/出行触发检索；原问题+最多3个改写查询并行 ChromaDB 召回，SHA256 内容去重，LLM 重排 |
| 主辅 Agent | 按融合意图及关键词领域确定主辅角色，asyncio.gather 并行生成后合并；应急、投诉、转人工走明确升级提示 |
| 动态 Skills | 每轮读取 Markdown/JSON，按 Agent 和消息关键词选择业务规范并注入 System Prompt |
| 三级记忆 | Redis 最近12轮及24小时TTL；ChromaDB 历史摘要和显式偏好；同步向量操作使用 asyncio.to_thread |
| 评测 | Orchestrator 端到端调用，Judge 四维1—5分，意图准确率、Recall@5/MRR@5/Hit@5、基线回归和建议 |

## 快速启动

```powershell
Copy-Item .env.example .env
# 在本地 .env 填 LLM_API_KEY、APP_API_TOKEN（自定义随机访问令牌）
docker compose up --build
```

访问 http://localhost:8000，输入 APP_API_TOKEN；接口文档为 `/docs`。

本地安装：Python 3.10+，`pip install -e ".[dev]"`，启动 Redis 后 `uvicorn app:app`。首次运行下载多语言 Embedding 模型，需要网络。ChromaDB 使用嵌入式持久化，不需要额外服务器。知识库读取 `docs/*.txt`，请替换成学校授权资料。示例文档不代表真实学校制度。

DeepSeek 默认配置见 `.env.example`。Claude 设置 `LLM_PROVIDER=claude`、`LLM_BASE_URL=https://api.anthropic.com/v1` 和账户实际可用的模型 ID。其他兼容服务填写包含 `/v1` 等前缀的完整 base URL，程序追加 `/chat/completions`。

```bash
curl http://localhost:8000/chat -H "Authorization: Bearer YOUR_APP_TOKEN" -H "Content-Type: application/json" -d '{"message":"食堂吃完饭怎么坐校车？","session_id":"demo"}'
```

当前接口为单用户演示，服务器固定身份为 demo-owner；正式多用户部署需要接入身份认证和授权。人工/投诉没有接真实工单系统，应急提示不会派遣人员。画像当前保存最近一轮提取出的显式偏好；知识文件更新采用幂等追加，删除旧资料需要重建数据卷。Prompt 规范只能降低回复偏离风险，不构成权限隔离机制。

## 测试与评测

```bash
python -m pytest -q
python -m evals.run --dataset evals/sample.jsonl --output evals/reports/latest.json
python -m evals.run --baseline evals/reports/latest.json --output evals/reports/candidate.json
```

离线测试不调用付费模型、不启动 Redis、不下载 Embedding。端到端评测需要真实 API、Redis 和模型，产生 API 费用。`sample.jsonl` 只有4个演示用例，不能用于证明效果；正式评测需独立标注、固定知识库快照与模型版本。检索评测样本需提供 `relevant_ids`（对应 Chroma chunk IDs），才会输出基线和优化检索指标。Judge 默认与生成模型相同，可在 `evaluate` 中注入独立 Judge。

**指标状态：** 93.1% 意图准确率、提升5.7%及检索提升7.8%/12.4%/10.4%均未在本仓库复现，不作为已验证结果。请使用真实标注集运行评测后更新简历。

## 目录

- `app.py`：FastAPI 生命周期、鉴权、聊天接口
- `src/campus_agent/pro/`：LLM、意图、RAG、编排、Skills、记忆
- `skills/`：可编辑业务规范
- `evals/`：评测与回归脚本
- `tests/pro/`：当前链路离线测试
- `tests/test_ingest.py`：上游 FAISS 测试，需 legacy 依赖，默认不运行

不要提交 `.env`、API Key、会话数据和用户画像。Docker 默认仅绑定本机端口。
