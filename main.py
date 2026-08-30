"""
项目启动入口，本地测试演示
"""
import logging
from campus_agent.utils.logger_config import setup_logging
setup_logging(level=logging.INFO, log_file="app.log")
from campus_agent.ingest import kb_load,get_kb_engine
import sys
import asyncio
from campus_agent.corpus_loader import load_faiss_store
from campus_agent.settings import LLM_API_KEY, KB_INDEX_DIR
from campus_agent.llm.client import chat_completion
from campus_agent.core.agent_engine import CampusAgent
from campus_agent.storage.memory_store import MemoryStore

logger = logging.getLogger(__name__)

async def main():
    # 校验密钥配置
    if not LLM_API_KEY:
        logger.error("未配置 LLM_API_KEY，请在.env 文件中填写密钥")
        sys.exit(1)

    index_path = KB_INDEX_DIR
    await kb_load(index_path)  # kb_load内部已经带reset_global_kb_state()，强制读磁盘
    engine = await get_kb_engine()

    # ======================新增：RAG底层检索调试======================
    test_query = "奖学金评定"
    print("\n" + "="*60)
    print(f"【直接调用kb_engine检索】提问：{test_query}")
    retrieved_docs = engine.search(test_query)
    print(f"检索返回文档数量: {len(retrieved_docs)}")
    for i, doc in enumerate(retrieved_docs):
        print(f"\n---召回片段 {i+1} ---")
        print(doc["content"])
    print("="*60 + "\n")
    # ==============================================================
    faiss_index, CORPUS = load_faiss_store(KB_INDEX_DIR)
    # corpus_loader 返回 List[Dict]，而 CampusAgent 期望 List[Tuple[str, str]]，此处转换
    CORPUS_TUPLES = [(d["content"], d["label"]) for d in CORPUS]

    # llm_func 传入异步的 chat_completion；corpus 为 docs 语料库
    agent = CampusAgent(llm_func=chat_completion, corpus=CORPUS_TUPLES, seg=engine)

    logger.info("\n===== 测试3：校园政策检索 =====")
    res3 = await agent.run(test_query)
    logger.info(f"AI回答：{res3}")


    logger.info("\n===== 测试4：MySQL 多轮记忆（同一 session 跨轮记住） =====")
    store = MemoryStore(max_window=20)
    mem_agent = CampusAgent(llm_func=chat_completion, corpus=CORPUS_TUPLES,
                            memory=store, session_id="demo_user_01")
    # 第一轮：自我介绍
    res4_1 = await mem_agent.run("我叫小明，请记住")
    logger.info(f"AI回答：{res4_1}")
    # 第二轮：不传任何额外信息，agent 应能通过数据库历史回忆起"我叫小明"
    res4_2 = await mem_agent.run("我叫什么名字？", session_id="demo_user_01")
    logger.info(f"AI回答（期望提到小明）：{res4_2}")
    # 展示库内全量记录
    logger.info(f"数据库内该会话共 {len(store.load_full_history('demo_user_01'))} 条记录")


if __name__ == "__main__":
    asyncio.run(main())
