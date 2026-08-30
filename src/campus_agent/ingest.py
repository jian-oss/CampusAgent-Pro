"""
知识库构建入口（工程落地版）
    - 管道：读取文档 → 清洗 → 切块 → 向量化建索引 → 保存/加载 → 检索
    - 单例：全局只加载一次 embedding 模型（线程安全懒加载）
    - CLI：python -m campus_agent.ingest --help

用法示例：
    # 构建目录下全部文档并保存
    python -m campus_agent.ingest --build docs/ --save kb_store

    # 增量追加（在已有索引上追加，不清空重建）
    python -m campus_agent.ingest --build docs/new/ --save kb_store --append

    # 直接检索（需先 build 或 load）
    python -m campus_agent.ingest --load kb_store --search "图书馆几点开放"

    # 构建后立即检索
    python -m campus_agent.ingest --build docs/ --query "奖学金评定"
"""
import logging
from campus_agent.utils.logger_config import setup_logging
setup_logging(level=logging.INFO, log_file="app.log")
import argparse
import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from campus_agent.doc_loader.load_document import load_document
from campus_agent.settings import (
    KB_CHUNK_OVERLAP,
    KB_CHUNK_SIZE,
    KB_INDEX_DIR,
    KB_TOP_K,
    KB_SUPPORTED_SUFFIXES,
)
from campus_agent.utils.text_cleaner import clean_text_string
from campus_agent.utils.text_splitter import split_text
from campus_agent.vector_store.faiss_store import LocalFaissRNG

logger = logging.getLogger(__name__)

# ==================== 结构化统计 ====================
@dataclass
class IngestStats:
    """一次构建过程的统计信息，供日志 / CLI / 上层服务展示"""

    total_files: int = 0
    success_files: int = 0
    total_chunks: int = 0
    index_total: int = 0
    elapsed_seconds: float = 0.0
    per_file: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files": {
                "total": self.total_files,
                "success": self.success_files,
            },
            "chunks_total": self.total_chunks,
            "index_total": self.index_total,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "per_file": self.per_file,
            "errors": self.errors,
        }

    def __str__(self) -> str:
        return (
            f"构建完成：共 {self.total_files} 个文件，成功 {self.success_files} 个，"
            f"切块 {self.total_chunks} 条，索引累计 {self.index_total} 条，"
            f"耗时 {self.elapsed_seconds:.2f}s"
            + (f"；失败 {len(self.errors)} 个：{'；'.join(self.errors)}" if self.errors else "")
        )


# ==================== 全局单例 ====================
_kb_engine: Optional[LocalFaissRNG] = None
_engine_lock: Optional[asyncio.Lock] = None
_lock_bound_loop_id: Optional[int] = None


def _get_engine_lock() -> asyncio.Lock:
    """
    获取引擎初始化锁，自动适配当前事件循环。
    ⚠️ 只能在 async 协程内部调用！
    """
    global _engine_lock, _lock_bound_loop_id
    current_loop = asyncio.get_running_loop()
    curr_loop_id = id(current_loop)

    # 锁不存在，或者锁绑定的loop和当前运行loop不一致 → 重建锁
    if _engine_lock is None or _lock_bound_loop_id != curr_loop_id:
        _engine_lock = asyncio.Lock()
        _lock_bound_loop_id = curr_loop_id
    return _engine_lock


async def get_kb_engine() -> LocalFaissRNG:
    """获取全局向量引擎，懒加载，双重检查异步锁保护"""
    global _kb_engine
    if _kb_engine is not None:
        return _kb_engine

    lock = _get_engine_lock()
    async with lock:
        # 二次判断，防止排队协程重复初始化
        if _kb_engine is None:
            _kb_engine = LocalFaissRNG()
    return _kb_engine


def reset_global_kb_state():
    """
    单元测试专用：重置全部全局状态
    每个测试用例执行完调用，消除用例之间污染
    """
    global _kb_engine, _engine_lock, _lock_bound_loop_id
    _kb_engine = None
    _engine_lock = None
    _lock_bound_loop_id = None

# ==================== 文档收集 ====================
def _collect_doc_files(folder_path: Path) -> Tuple[List[Path], List[str]]:
    """收集目录下受支持格式的文档文件

    :return: (文件列表, 错误信息列表)
    """
    if not folder_path.exists():
        return [], [f"目录不存在：{folder_path}"]
    if not folder_path.is_dir():
        return [], [f"路径不是目录：{folder_path}"]

    files = [
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in KB_SUPPORTED_SUFFIXES
    ]
    if not files:
        return [], [f"目录 {folder_path} 下没有 {KB_SUPPORTED_SUFFIXES} 文档"]
    files.sort(key=lambda p: p.name)
    return files, []


# ==================== 构建管道 ====================
async def build_kb_single_file(file_path: str | Path) -> LocalFaissRNG:
    """异步：读取单个文件 → 清洗 → 切块 → 构建本地向量索引"""
    fp = Path(file_path)
    if not fp.exists():
        raise FileNotFoundError(f"文件不存在：{fp.resolve()}")

    start = time.perf_counter()
    # 1. 读取文件（同步 IO，丢线程）
    raw_text = await asyncio.to_thread(load_document, str(fp))
    # 2. 清洗文本（纯函数，直接处理字符串）
    clean_txt = await asyncio.to_thread(clean_text_string, raw_text)
    # 3. 文本切块（纯函数，直接处理字符串）
    chunk_list = await asyncio.to_thread(
        split_text, clean_txt, KB_CHUNK_SIZE, KB_CHUNK_OVERLAP
    )
    if not chunk_list:
        logger.warning(f"文件 {fp.name} 清洗后无有效文本，未建索引")

    corpus: List[Tuple[str, str]] = [(ck, fp.name) for ck in chunk_list]
    engine = await get_kb_engine()
    # 4. 构建向量索引（encode 属 CPU 密集，丢线程）
    await asyncio.to_thread(engine.add_documents, corpus)

    logger.info(f"单文件构建完成：{fp.name}，切块 {len(chunk_list)} 条，耗时 {time.perf_counter() - start:.2f}s")
    return engine


async def build_kb_directory(folder_path: str | Path, append: bool = False) -> Tuple[LocalFaissRNG, IngestStats]:
    """异步：批量读取文件夹下全部文档 → 清洗 → 切块 → 构建/追加知识库
    :param folder_path: 文档目录
    :param append: True 时在已有索引上追加；False 时全量重建
    :return: (引擎实例, 构建统计)
    """
    folder = Path(folder_path)
    files, errors = _collect_doc_files(folder)
    stats = IngestStats(total_files=len(files), errors=errors)
    if not files:
        raise FileNotFoundError("；".join(errors) if errors else f"目录 {folder} 下没有文档")

    start = time.perf_counter()
    engine = await get_kb_engine()
    if not append:
        # 全量模式：先清空再构建
        await asyncio.to_thread(engine.clear)

    # 单文件读取失败不应中断整个流程
    for fp in files:
        try:
            raw_text = await asyncio.to_thread(load_document, str(fp))
        except Exception as e:
            stats.errors.append(f"{fp.name}: {e}")
            logger.warning(f"读取失败，跳过：{fp.name}：{e}")
            continue

        clean_txt = await asyncio.to_thread(clean_text_string, raw_text)
        chunk_list = await asyncio.to_thread(
            split_text, clean_txt, KB_CHUNK_SIZE, KB_CHUNK_OVERLAP
        )
        if not chunk_list:
            stats.errors.append(f"{fp.name}: 清洗后无有效文本")
            logger.warning(f"文件 {fp.name} 清洗后无有效文本，跳过")
            continue

        corpus: List[Tuple[str, str]] = [(ck, fp.name) for ck in chunk_list]
        await asyncio.to_thread(engine.add_documents, corpus)
        stats.success_files += 1
        stats.total_chunks += len(chunk_list)
        stats.per_file.append({"file": fp.name, "chunks": len(chunk_list)})

    stats.index_total = len(engine.document)
    stats.elapsed_seconds = time.perf_counter() - start
    logger.info(f"目录构建完成：{folder}，{stats}")
    return engine, stats


# ==================== 持久化 ====================
def _index_paths(index_dir: str) -> Tuple[str, str]:
    """由目录路径推导索引/文档文件路径，保证配套存储"""
    return (
        str(Path(index_dir) / "index.index"),
        str(Path(index_dir) / "docs.json"),
    )


async def kb_save(index_dir: str | Path = KB_INDEX_DIR) -> bool:
    """异步保存索引到磁盘（index_dir 目录下生成 index.index + docs.json + meta）

    :raises FaissStoreError: 索引为空或保存失败
    """
    engine = await get_kb_engine()
    index_path, doc_path = _index_paths(str(index_dir))
    ret = await asyncio.to_thread(engine.save_index, index_path, doc_path)
    if ret is not True:
        raise RuntimeError(f"保存向量库失败：{ret}")
    return True


async def kb_load(index_dir: str | Path = KB_INDEX_DIR) -> bool:
    """异步从磁盘加载索引，不用重新解析文档

    :raises FaissStoreError / IndexIncompatibleError: 加载失败原因
    """
    engine = await get_kb_engine()
    index_path, doc_path = _index_paths(str(index_dir))
    ok = await asyncio.to_thread(engine.load_index, index_path, doc_path)
    if not ok:
        raise RuntimeError("加载本地向量索引失败，请检查文件路径")
    return ok


async def kb_search(query: str, top_k: int = KB_TOP_K) -> List[Dict[str, Any]]:
    """RAG 检索入口

    :return: [{"content":"xxx","label":"来源文件名","seq": n}, ...]
    """
    if not query or not query.strip():
        raise ValueError("检索 query 不能为空")
    engine = await get_kb_engine()
    results = await asyncio.to_thread(engine.search, query, top_k)
    logger.info(f"检索「{query}」返回 {len(results)} 条")
    return results


# ==================== CLI ====================
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="campus_agent.ingest",
        description="校园知识库构建与检索工具",
    )
    parser.add_argument("--build", type=str, metavar="DIR", help="构建指定目录下全部文档")
    parser.add_argument("--file", type=str, metavar="FILE", help="构建单个文档")
    parser.add_argument("--save", type=str, metavar="DIR", help="构建后保存索引到此目录（默认增量保存到 KB_INDEX_DIR）")
    parser.add_argument("--load", type=str, metavar="DIR", help="加载已有索引目录")
    parser.add_argument("--append", action="store_true", help="构建时在已有索引上追加，不清空重建")
    parser.add_argument("--search", type=str, metavar="QUERY", help="检索并打印结果")
    parser.add_argument("--query", type=str, metavar="QUERY", help="构建后立即检索")
    parser.add_argument("--top-k", type=int, default=KB_TOP_K, help=f"检索返回条数（默认 {KB_TOP_K}）")
    parser.add_argument("--index-dir", type=str, default=KB_INDEX_DIR, help="索引目录（默认读配置 KB_INDEX_DIR）")
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    """CLI 主逻辑。返回退出码 0=成功 / 1=失败"""
    # 1. 加载已有索引（若指定）
    if args.load:
        try:
            await kb_load(args.load)
            logger.info(f"索引已加载：{args.load}")
        except Exception as e:
            logger.error(f"加载索引失败：{e}")
            return 1

    # 2. 构建
    if args.build or args.file:
        try:
            if args.file:
                await build_kb_single_file(args.file)
                logger.info(f"单文件构建完成：{args.file}")
            else:
                _, stats = await build_kb_directory(args.build, append=args.append)
                print(f"\n[统计] {stats}\n")
            if args.save:
                await kb_save(args.save)
                logger.info(f"索引已保存：{args.save}")
            elif not args.load:
                # 未指定 load/save 时，默认保存到配置目录，避免丢了刚构建的数据
                await kb_save(args.index_dir)
                logger.info(f"索引已保存：{args.index_dir}")
        except Exception as e:
            logger.error(f"构建失败：{e}")
            return 1

    # 3. 检索
    query = args.search or args.query
    if query:
        try:
            results = await kb_search(query, top_k=args.top_k)
            if not results:
                print("未检索到相关内容")
            for r in results:
                print(f"【来源：{r['label']}】{r['content']}")
                print("-" * 60)
        except Exception as e:
            logger.error(f"检索失败：{e}")
            return 1

    # 4. 未指定任何操作
    if not (args.build or args.file or args.load or query):
        print("未指定操作。使用 --help 查看用法。")
        print("示例：python -m campus_agent.ingest --build docs/ --save kb_store")
        return 1

    return 0


def main() -> int:
    """同步 CLI 入口（argparse + asyncio.run）"""
    parser = _build_cli_parser()
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


async def demo() -> None:
    """完整 demo：构建 → 检索 → 打印组装 Prompt（供直接运行测试）"""
    # 1. 构建知识库（单文件）
    await build_kb_single_file("D:/zhuomianwenjian/pycharm_basic/CampusAgent/docs/demo_policy.txt")
    # 保存到硬盘
    await kb_save("./kb_store")

    # 2. 检索，获取 RAG 上下文
    retrieve_docs = await kb_search("图书馆几点开放", top_k=KB_TOP_K)
    print("检索返回片段：")
    for d in retrieve_docs:
        print(f"【来源：{d['label']}】{d['content']}")
        print("-" * 60)

    # 3. 拼接上下文给大模型
    context = "\n---\n".join([item["content"] for item in retrieve_docs])
    user_question = "图书馆几点开放"
    prompt = f"""参考下面文档回答用户问题。
参考资料：
{context}
用户提问：{user_question}
"""
    print("\n=== 组装后的 Prompt ===")
    print(prompt)

    # 下次启动直接加载，不需要重新解析文件
    # await kb_load("./kb_store")
    # res = await kb_search("奖学金评定", top_k=3)
"""
if __name__ == "__main__":
    # =========在这里写调试代码=========
    async def debug_main():
        # 1 指定你的磁盘索引目录（绝对路径，避免工作目录坑）
        # 加载磁盘索引（kb_load内部已经调用reset_global_kb_state）
        await kb_load(index_path)

        # 2 执行检索，换成你新文档独有的关键词
        query = "奖学金评定条件"
        results = await kb_search(query, top_k=3)

        # =========打印调试信息=========
        print(f"\n=======检索query:{query}，返回条数：{len(results)}=======")
        for idx, item in enumerate(results):
            print(f"\n----------片段 {idx+1} ----------")
            print(f"来源文件名：{item['label']}")
            print(f"片段内容：{item['content']}")

    asyncio.run(debug_main())
"""





