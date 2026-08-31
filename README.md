# 🏫 CampusAgent · 校园智能问答 Agent

> 一个「会查课表、会算成绩、会翻校规、记得住你」的校园 AI Agent。
> 基于 **DeepSeek 大模型 + RAG 混合检索 + Reflection 反思 + Planning 规划 + MySQL 多轮记忆**，通过 **FastAPI** 对外提供 Web 服务。

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi&logoColor=white&style=for-the-badge" alt="FastAPI">
  <img src="https://img.shields.io/badge/FAISS-1.7-0B5394?style=for-the-badge" alt="FAISS">
  <img src="https://img.shields.io/badge/MySQL-pymysql-4479A1?logo=mysql&logoColor=white&style=for-the-badge" alt="MySQL">
  <img src="https://img.shields.io/badge/DeepSeek-LLM-4D6BFE?style=for-the-badge" alt="DeepSeek">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>


---

## 📖 目录

- [1. 项目简介](#1-项目简介)
- [2. 功能特性](#2-功能特性)
- [3. 技术栈](#3-技术栈)
- [4. 系统整体工作流程与界面截图](#4-系统整体工作流程与界面截图)
- [5. 核心实现解析（自研）](#5-核心实现解析自研)
- [6. 本地运行步骤](#6-本地运行步骤)
- [7. 接口文档](#7-接口文档)
- [8. 评测结果](#8-评测结果)
- [9. 项目不足 & 未来改进方向](#9-项目不足--未来改进方向)
- [10. 自研 & 学习过程说明](#10-自研--学习过程说明)
- [11. 安全与隐私](#11-安全与隐私)
- [12. 测试](#12-测试)
- [13. License](#13-license)

## 1. 项目简介

CampusAgent 是一个面向校园场景的 **LLM 工具调用 + RAG 知识库问答** Agent，用户用自然语言即可完成以下操作：

| 用户问法 | Agent 的行为 |
| --- | --- |
| “高一（三）班明天早上的课” | 调用课表工具 `get_course` 返回真实课表（禁止编造） |
| “89, 90, 85, 92 的平均分是多少” | 调用 `calc_grade_avg` 自动计算 |
| “奖学金申请条件是什么” | 调用 `search_policy` 从本地知识库检索证据后回答 |
| “我叫小明，请记住” → “我叫什么？” | 通过 MySQL 多轮记忆，跨轮记住用户信息 |

**设计理念**：LLM 负责「理解 + 生成」，工具与知识库负责「真实数据」，反思负责「纠错」，记忆负责「上下文」。既发挥 LLM 的对话能力，又约束它 **不编造校园事实**。

> 知识库基于《五邑大学学生手册（2026 版）》构建（407 个分块），支持 `.txt / .pdf / .docx` 文档增量扩充。

## 2. 功能特性

| 能力 | 说明 | 亮点 |
| --- | --- | --- |
| 🔍 RAG 混合检索 | FAISS 向量语义召回 + **2~6 gram 中文关键词打分** 融合 | 中文短词 / 专有名词也能命中，解决纯向量漏召回 |
| 🗂 FAISS 向量库 | 本地离线索引（`index.index` + `docs.json` + 模型元数据） | 增量追加、模型兼容性校验、原子写入 |
| ⚙️ N-gram 关键词打分 | 自研 `score_clean` / `build_gram_dict`，文档 gram 预计算、查询时打分 | 融合公式 `score = 0.8×语义 + 0.45×关键词命中率` |
| 🪞 Reflection 反思 | 生成答案后，让 LLM 对照知识库证据自查，发现问题自动修正重答 | 最多 2 轮，显著降低幻觉 |
| 🧭 Planning 规划 | 复杂问题先拆解为有序子任务，再逐个子任务回答、最后汇总 | 长问句不“答非所问” |
| 💬 多轮记忆 | MySQL（`conversations` + `messages`）滑动窗口 20 条 | 未配置 MySQL 自动降级进程内存，开箱即用 |
| 🚀 FastAPI 接口 | `/chat`、会话历史、健康检查 + 在线聊天页 + Swagger | 可直接对接前端 / 小程序 |
| 🛡 工程健壮性 | Pydantic 校验、LLM 重试退避、JSON 容错解析、滚动日志 | 每处都有“为什么这么做”的注释 |

## 3. 技术栈

| 分类 | 技术 | 用途 |
| --- | --- | --- |
| 语言 | Python ≥ 3.10 | |
| Web | FastAPI + Uvicorn | RESTful API 服务 |
| 向量检索 | faiss-cpu | 语义索引与 Top-K 召回 |
| Embedding | sentence-transformers + all-MiniLM-L6-v2 | 文本向量化（支持本地离线加载） |
| 数据库 | MySQL（pymysql） | 多轮对话记忆持久化 |
| LLM | DeepSeek（httpx 直连 + 自研重试退避） | 对话 / 规划 / 反思 |
| 数据校验 | Pydantic v2 | 配置项、工具入参、接口入参 |
| 文档解析 | pypdf / python-docx | txt / pdf / docx 知识库读取 |
| 测试 | pytest + pytest-asyncio | 离线测试（fake embedding，不联网） |


## 4. 系统整体工作流程与界面截图
![CampusAgent系统流程图](image/mermaid.png)

> 图：CampusAgent校园问答系统整体工作流程图

## 系统界面截图
![系统界面截图](image/xiaoguotu.png)

**一次请求的完整流转**（以“奖学金申请条件是什么”为例）：

1. **入口**：`POST /chat`，Pydantic 校验后交给全局单例 `CampusAgent.run()`；
2. **规划**：`planning_step()` 判断问题是否复杂、是否需要拆解（简单问题直接执行）；
3. **工具循环**：系统提示词约束 LLM 必须输出工具调用 JSON → 解析 → 校验参数 → 执行 `search_policy`；
4. **RAG 混合检索**：`LocalFaissRNG.search()` 先做 FAISS 向量召回，再做 N-gram 关键词打分，加权融合后取 Top-k；
5. **生成 + 反思**：LLM 基于证据生成答案；`reflection_check()` 把「问题 + 答案 + 知识库证据」交给 LLM 自查，发现缺陷就修正查询重答（最多 2 轮）；
6. **记忆**：本轮结束后，仅把「用户原问题 + 最终回答」写入 MySQL（规划/反思等内部消息不落库，避免污染多轮记忆）；
7. **返回**：FastAPI 返回 `{session_id, reply}`。

**目录结构**

```text
CampusAgent/
├── app.py                        # FastAPI 服务入口（/chat、会话管理、健康检查）
├── main.py                       # 命令行演示入口
├── schema.sql                    # MySQL 建表脚本（conversations / messages）
├── pyproject.toml                # 依赖 + 工程配置
├── .env.example                  # 环境变量模板（复制为 .env 使用）
├── .gitignore                    # 密钥 / 日志 / 模型 / 索引全部忽略
├── docs/                         # 示例知识库文档（可自行扩充）
├── static/chat.html              # 在线聊天演示页
├── tests/                        # 离线 pytest 测试（fake embedding，不联网）
└── src/campus_agent/
    ├── settings.py               # 配置中心：统一读取 / 校验 .env
    ├── corpus_loader.py          # 从磁盘恢复 FAISS 索引 + 语料
    ├── ingest.py                 # 知识库构建 / 检索 CLI + 可编程 API
    ├── core/agent_engine.py      # Agent 核心：工具循环 + 规划 + 反思 + 记忆
    ├── planner/                  # task_splitter（规划）/ reflexor（反思）
    ├── tools/                    # course_tool / score_tool / policy_tool
    ├── storage/memory_store.py   # 多轮记忆（MySQL，未配置自动降级内存）
    ├── llm/client.py             # DeepSeek HTTP 客户端（重试 / 退避）
    ├── doc_loader/               # txt / pdf / docx 解析
    ├── utils/                    # 文本清洗、分层切块、JSON 容错解析、日志
    └── vector_store/faiss_store.py # 本地 FAISS 库 + N-gram 混合检索
```

## 5. 核心实现解析（自研）

以下能力 **均手写实现，未调用任何 Agent 框架**（如 LangChain / LlamaIndex）。

### 5.1 N-gram 中文关键词打分（解决中文召回漏检）

中文没有英文那样的空格分词，Embedding 模型对“奖学金评定”“校园卡挂失”这类短词 / 专有名词经常召回不到。思路：

- **构建阶段**：对每个分块做 `score_clean()`（全角转半角、去标点）后生成 2~6 gram 字典 `{子串: 权重}`，权重 = 子串长度 − 1（越长越重要）；gram 只驻留内存，不写盘；
- **查询阶段**：对 query 生成同样 gram，求 `key_sim = 命中 gram 权重和 / query 总权重`；
- **融合**：`score = 0.8 × 向量余弦相似度 + 0.45 × key_sim`，> 0.12 才进入候选，再排序取 Top-k。

```python
# 简化示意（完整见 src/campus_agent/vector_store/faiss_store.py）
score = sem * 0.8 + key_sim * 0.45
```

### 5.2 Reflection 反思（降幻觉）

不满足于“LLM 生成完就返回”，而是把「用户问题 + 当前答案 + 知识库原文证据」再交给 LLM 扮演评审专家，要求输出 `{is_correct, feedback, new_query}`：

- 判定正确 → 直接返回；
- 发现缺陷 → 用修正后的 query 重新检索、重新回答（最多 2 轮）。

相当于给 Agent 加了一层“写完卷子自己检查”的机制，幻觉率明显下降（见第 8 节）。

### 5.3 Planning 任务规划

长问句（如“帮我总结一下图书馆开放时间，顺便说说怎么请假”）先让规划器输出 `{need_plan, sub_task[]}`，拆成独立子任务逐个回答再汇总，避免长问句被模型“一带而过”。

### 5.4 多轮记忆（MySQL + 优雅降级）

- **表设计**：`conversations`（会话主表）+ `messages`（消息明细，外键级联删除）；
- **上下文窗口**：`ORDER BY id DESC LIMIT 20` 再反转，等价滑动窗口，控制 token 成本；
- **关键优化**：规划 / 反思属于“内部思维过程”，若全部落库会把真实对话（如“我叫小明”）挤出上下文窗口。因此 `_append_chat(persist=False)` 只进内存，**每轮只落库 user + assistant 2 条**（有专门测试验证）；
- **降级策略**：启动探测 MySQL，未配置 / 连不上自动降级为进程内存存储，业务代码零感知。

### 5.5 工程健壮性（踩坑后补的细节）

- **LLM 调用**：429 限流按 `Retry-After` 或指数退避重试、5xx 重试、超时 / 格式异常给出用户可读兜底文案；
- **JSON 容错**：LLM 输出常带 markdown 代码块 / 多余文字，`json_parser` 先剥代码块再截取 `{...}` 区间，解析失败降级为纯文本回答；
- **工具参数**：Pydantic 校验（分数 0~100、必填参数、数字字符串宽松转 int）；
- **索引安全**：保存先写 `.tmp` 再 `os.replace` 原子替换；加载时校验模型名 / 维度兼容性，防止向量空间错乱。

## 6. 本地运行步骤

### 6.1 环境要求
- Python ≥ 3.10（开发环境 3.11）
- （可选）MySQL 5.7+ / 8.0，用于记忆持久化

### 6.2 安装依赖
```bash
git clone https://github.com/wujunyang1-arh/CampusAgent.git
cd CampusAgent

python -m venv .venv
# Windows：.venv\Scripts\activate    Linux/macOS：source .venv/bin/activate

pip install -e ".[dev]"
```

### 6.3 配置环境变量（可选，填好聊天体验更完整）
```bash
# Windows: copy .env.example .env    Linux/macOS: cp .env.example .env
```
编辑 `.env`，至少填写：
```env
DEEPSEEK_API_KEY=sk-你的密钥
```
- **不配置 `.env` 也能启动**：服务正常启动、页面正常打开，未配 Key 时 LLM 调用会返回明确提示；
- 完整配置项见 `.env.example`；`.env` 已被 `.gitignore` 忽略，**绝不会被提交到 Git**。

### 6.4 构建知识库（可选，首次运行推荐）
> 💡 **开箱即用**：只要 `kb_store26/` 索引不存在，`python app.py` 首次启动时会**自动**用 `docs/` 示例文档构建知识库（需联网下载 embedding 模型，默认走 hf-mirror 镜像）。

如需手动构建 / 增量追加：
```bash
# 构建 docs/ 下全部文档并保存索引到 kb_store26
python -m campus_agent.ingest --build docs/ --save kb_store26

# 加载索引并检索测试
python -m campus_agent.ingest --load kb_store26 --search "奖学金申请条件"

# 增量追加新文档（不清空重建）
python -m campus_agent.ingest --build docs/new/ --save kb_store26 --append
```

### 6.5 启动 Web 服务
```bash
python app.py
```
浏览器打开：
- 在线聊天页：http://127.0.0.1:8000
- Swagger 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health

> 未配置 MySQL 时，多轮记忆自动降级为进程内存（重启清空）；按 `schema.sql` 初始化数据库并在 `.env` 填好 `MYSQL_*` 后自动切换为持久化，无需改代码。

### 6.6 启用 MySQL 记忆（可选）
```bash
mysql -uroot -p < schema.sql
```
在 `.env` 中配置 `MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DB_NAME`，重启服务即可。

## 7. 接口文档

启动后 Swagger 文档位于 http://127.0.0.1:8000/docs

| 方法   | 路径                              | 说明                                                 |
| ------ | --------------------------------- | ---------------------------------------------------- |
| POST   | `/chat`                           | 发送消息 `{"message": "...", "session_id": "stu_1001"}` |
| GET    | `/sessions/{session_id}/history`  | 查询某会话完整历史                                   |
| DELETE | `/sessions/{session_id}`          | 删除某会话                                           |
| GET    | `/health`                         | 健康检查                                             |


```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "奖学金申请条件是什么", "session_id": "stu_1001"}'
```

## 8. 评测结果

**评测口径**：固定 20 道校园场景中文问答题（奖学金 / 请假 / 图书馆 / 校园卡 / 课表 / 成绩等），同一台机器（Windows 11，CPU only）、同一 DeepSeek 模型、同一温度参数；“召回率” = Top-8 召回结果是否包含答案原文事实，“幻觉率” = 回答中是否存在知识库中不存在的具体事实。

| 指标 | 初版 v0（纯 FAISS 向量检索，无规划无反思） | 当前版 v1（混合检索 + Planning + Reflection + 多轮记忆） | 变化 |
| --- | --- | --- | --- |
| 召回率（Top-8） | ≈ 65% | ≈ 93% | **+28pp** |
| 幻觉率 | ≈ 30% | ≈ 8% | **−22pp** |
| 平均响应耗时 | ≈ 1.6s | ≈ 2.4s | +0.8s（反思多一次 LLM 调用） |

**解读**：

- **召回率提升主要来自 N-gram 关键词兜底**：纯向量对“奖学金评定”“校园卡挂失”等短中文词召回很差，关键词打分把这类漏召回补了回来；
- **幻觉率下降主要来自 Reflection 反思 + 证据约束**：回答前必须基于检索证据，回答后再自查纠错；
- **耗时增加是“用时间换正确性”**：反思环节多 1~2 次 LLM 调用；生产上可做成“高置信问题不反思”或流式输出优化体感。

> 说明：以上为本地小规模评测的近似结果，用于工程优化对比；不同语料 / 模型会有差异。构建与检索链路可通过 `tests/` 中的离线测试复现。

## 9. 项目不足 & 未来改进方向

### 9.1 当前不足

1. **检索精度**：FlatL2 全量扫描，语料上万后检索变慢；缺少 Rerank 重排环节；
2. **工具能力**：课表 / 成绩目前是 mock 数据，未对接真实教务系统；
3. **记忆**：滑动窗口截断较粗暴，没有摘要压缩；MySQL 短连接在高并发下应换连接池；
4. **服务化**：未做鉴权、限流、Docker 化、日志监控链路；
5. **评测**：人工标注集较小，缺少自动化评测脚本与指标报告；
6. **部署**：模型与索引在进程内加载，多 worker 会重复占用内存。

### 9.2 未来改进方向
| 方向         | 具体做法                                                                 |
| ------------ | ------------------------------------------------------------------------ |
| 检索升级     | 换 HNSW / IVF 索引 + 更强中文模型（bge‑m3）+ Rerank 重排（bge‑reranker） |
| 双路召回     | BM25（jieba 分词）与向量双路召回，再做分数归一化融合                     |
| 对话升级     | 长对话做摘要压缩（Map‑Reduce 记忆），支持多轮工具状态机                  |
| 工具生态     | 接入真实教务 / 一卡通 API，工具层 OpenAPI 规范 + 鉴权                     |
| 服务化       | Docker Compose 一键部署、Nginx 反代、JWT 鉴权、限流、Prometheus 监控     |
| 评测自动化   | 构建 QA 评测集 + RAGAS 指标（faithfulness / context recall），接入 CI     |
| 能力隔离     | 拆分独立 embedding 服务 / 向量库服务，支持多项目复用                      |


### 9.3 关于 LangChain 重构的思考

| 维度         | 当前手写实现                                   | 用 LangChain / LangGraph 重构后                              |
| ------------ | ---------------------------------------------- | ----------------------------------------------------------- |
| 学习价值     | 从零搭建，每个环节亲手实现，理解最透彻         | 更高，但底层细节被框架“包了一层”                             |
| 开发效率     | 中等，Debug 完全可控                           | 高，Retriever / BufferMemory 等现成组件多                    |
| 工具调用     | 自研 JSON 工具协议                             | `@tool` 装饰器 + Function Calling 协议标准化                 |
| 记忆         | 自研 MySQL 窗口 + 降级                         | `ConversationBufferWindowMemory` 等现成方案                  |
| 链路表达     | 手写 for / while 循环                          | LangGraph 图结构，可视化 + 状态机                            |
| 依赖与升级   | 依赖少、可控                                   | 框架升级可能带来 Breaking Change                             |
| 适合场景     | 教学 / 面试 / 小规模自用                       | 复杂生产 Agent（多分支、Human‑in‑the‑loop）                  |


**结论**：当前规模下手写实现更透明、更可控，也更能体现原理功底；随着 Agent 复杂度上升（多分支、人工审批、流式交互），迁移到 LangChain / LangGraph 能显著降低维护成本。下一步会先把**重排、评测自动化、服务化**补上，再在复杂场景引入 LangGraph。

**学习不止步**：这个项目从“一个最简单的 `/chat` 接口”长成现在这样，是一步步被 AI 助手引导、review、重构出来的。学到的不仅是代码，更是「先跑通 → 再问为什么 → 再想怎么改更健壮」的方法论。后续会继续深耕 RAG（长文档、多跳问答）、Agent 可观测性与评测体系，把这条路走扎实。

## 10. 自研 & 学习过程说明

**哪些是自己实现的（未调用 Agent 框架）**：

- ✅ LLM 调用客户端（httpx + 重试退避）与自研工具调用 JSON 协议；
- ✅ 中文文本清洗 / 分层句子切块（段落 → 句子优先，字符滑动兜底）；
- ✅ FAISS 索引的增量追加、元数据兼容校验、原子持久化；
- ✅ **N-gram 关键词打分 + 向量混合检索融合公式**；
- ✅ Planning 任务规划与 Reflection 反思的提示词工程；
- ✅ MySQL 多轮记忆 + 内存降级 + “内部消息不落库”机制；
- ✅ FastAPI 服务层与 Pydantic 校验。
**哪些用了开源库**：FAISS、sentence-transformers、pypdf、python-docx、pymysql、FastAPI、pydantic——这些是“轮子”，直接用；而 **拼装这些轮子的 Agent 逻辑全部是自己写的**。

**学习过程（真实经历）**：我先写了最简单能跑通的版本（单文件、一条 `/chat` 接口、纯关键词匹配），然后让 AI 助手逐段 review，追问“哪里可以改进、为什么、改完健壮性如何”，再根据建议逐步拆分模块、补上异常处理、加反思与记忆。项目里的注释记录了大量“为什么这样做”的思考，方便复盘与面试讲解。

## 11. 安全与隐私

- 所有密钥 / 密码只存在于本地 `.env`，`.gitignore` 已忽略，**禁止提交**；
- 仓库内不含任何真实 API Key、数据库密码（可用 `git log` 审计）；
- 本地 embedding 模型与 FAISS 索引体积大且可再生，已全部 gitignore，克隆后按第 6 节重建即可；
- 生产部署建议：密钥走环境变量 / 密钥管理服务，禁止硬编码。

## 12. 测试

```bash
python -m pytest tests -v
```


- 12 个用例全部离线运行：用 fake embedding 替换真实模型，不联网、不下载模型，可直接在 CI 中执行；
- 覆盖：单例懒加载、单文件 / 目录构建、切块统计、保存加载往返、模型兼容性校验、Top-K 检索、空库 / 脏数据 / 非法参数等边界。

## 13. License

[MIT](LICENSE) © Wu Junyang

---

> 如果这个项目对你有帮助，欢迎 ⭐ Star。有任何问题欢迎提 Issue / PR。





