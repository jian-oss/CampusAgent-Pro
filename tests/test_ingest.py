"""知识库构建/检索链路离线测试（不依赖真实 embedding 模型与网络）"""
import sys
from pathlib import Path

import numpy as np
import pytest

# 允许从 src 导入（pytest.ini 已配 pythonpath，此处兜底）
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from campus_agent import ingest
from campus_agent.vector_store.faiss_store import IndexIncompatibleError, LocalFaissRNG


# ==================== 复用最小可测文档 ====================
POLICY_TXT = """图书馆开放时间：周一至周日 8:00 - 22:00。
国家奖学金每人每年 8000 元。
学生请假 3 天以内（含 3 天）由辅导员审批。
食堂第一食堂营业时间 6:30 - 21:00。
"""


@pytest.fixture(autouse=True)
def reset_singleton():
    """每个用例前重置全局单例，避免测试间相互污染"""
    ingest.reset_global_kb_state()
    yield
    ingest.reset_global_kb_state()


class FakeEmbeddingModel:
    """轻量 fake：哈希文本 → 确定性向量。只用于链路测试，不参与真实检索效果评估"""

    def __init__(self, model_name: str = "fake-model"):
        self.model_name = model_name
        self.hidden_size = 64

    def encode(self, texts, convert_to_numpy=False):
        arr = np.zeros((len(texts), self.hidden_size), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                arr[i, ord(ch) % self.hidden_size] += 1.0
        return arr

    def get_sentence_embedding_dimension(self):
        return self.hidden_size

    def get_embedding_dimension(self):
        """与 faiss_store.load_index 中的维度校验接口对齐"""
        return self.hidden_size


def patch_faiss_store(monkeypatch, model_name: str = "fake-model"):
    """将 LocalFaissANG 的模型替换为 fake，避免真实加载大模型"""
    fake = FakeEmbeddingModel(model_name)

    def fake_init(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        self._model = fake
        self._model_name = model_name
        self.index = None
        self.document = []
        self.meta = {}

    monkeypatch.setattr(LocalFaissRNG, "__init__", fake_init)
    monkeypatch.setattr(LocalFaissRNG, "local_model_dir", None, raising=False)
    return fake


@pytest.fixture
def fake_engine(monkeypatch):
    return patch_faiss_store(monkeypatch)


# ==================== 单例与懒加载 ====================
@pytest.mark.asyncio
async def test_get_kb_engine_singleton(fake_engine):
    e1 = await ingest.get_kb_engine()
    e2 = await ingest.get_kb_engine()
    assert e1 is e2, "get_kb_engine 应返回同一实例（单例）"
    assert e1._model_name == "fake-model"


# ==================== build_kb_single_file ====================
@pytest.mark.asyncio
async def test_build_kb_single_file(tmp_path, fake_engine):
    doc = tmp_path / "policy.txt"
    doc.write_text(POLICY_TXT, encoding="utf-8")

    engine = await ingest.build_kb_single_file(str(doc))
    assert len(engine.document) > 0, "应能切出至少一个分块"
    for d in engine.document:
        assert d["label"] == "policy.txt"


@pytest.mark.asyncio
async def test_build_kb_single_file_not_exists(fake_engine):
    with pytest.raises(FileNotFoundError):
        await ingest.build_kb_single_file("/no/such/file.txt")


@pytest.mark.asyncio
async def test_build_kb_single_file_bad_suffix(tmp_path, fake_engine):
    doc = tmp_path / "bad.exe"
    doc.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        await ingest.build_kb_single_file(str(doc))


# ==================== build_kb_directory ====================
@pytest.mark.asyncio
async def test_build_kb_directory_stats(tmp_path, fake_engine):
    (tmp_path / "a.txt").write_text(POLICY_TXT, encoding="utf-8")
    (tmp_path / "b.txt").write_text("校园卡挂失需携带学生证到卡务中心办理。", encoding="utf-8")
    (tmp_path / "ignore.log").write_text("不该被收集", encoding="utf-8")

    engine, stats = await ingest.build_kb_directory(str(tmp_path))
    assert stats.total_files == 2, "只统计支持的 .txt"
    assert stats.success_files == 2
    assert stats.total_chunks > 0
    assert stats.index_total == len(engine.document) > 0


@pytest.mark.asyncio
async def test_build_kb_directory_empty(tmp_path, fake_engine):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        await ingest.build_kb_directory(str(empty))


# ==================== 保存 / 加载 / 兼容性 ====================
@pytest.mark.asyncio
async def test_save_and_load_roundtrip(tmp_path, fake_engine):
    kb_dir = tmp_path / "kb_store"
    doc = tmp_path / "policy.txt"
    doc.write_text(POLICY_TXT, encoding="utf-8")

    await ingest.build_kb_single_file(str(doc))
    assert await ingest.kb_save(str(kb_dir)) is True

    # 新建实例加载，验证不重新解析文件也能取回文档
    ingest.reset_global_kb_state()
    assert await ingest.kb_load(str(kb_dir)) is True
    engine = await ingest.get_kb_engine()
    assert len(engine.document) > 0
    result = await ingest.kb_search("图书馆 开放时间", top_k=1)
    assert len(result) == 1


@pytest.mark.asyncio
async def test_load_incompatible_model_rejected(tmp_path, fake_engine, monkeypatch):
    kb_dir = tmp_path / "kb_store"
    doc = tmp_path / "policy.txt"
    doc.write_text(POLICY_TXT, encoding="utf-8")

    await ingest.build_kb_single_file(str(doc))
    await ingest.kb_save(str(kb_dir))

    # 换一个"模型"再加载 → 应因 meta 模型名不匹配被拒
    ingest.reset_global_kb_state()
    patch_faiss_store(monkeypatch, model_name="fake-model-v2")
    with pytest.raises(IndexIncompatibleError):
        await ingest.kb_load(str(kb_dir))


# ==================== 检索 ====================
@pytest.mark.asyncio
async def test_search_before_build_returns_empty(fake_engine):
    assert await ingest.kb_search("图书馆几点开放") == []


@pytest.mark.asyncio
async def test_search_top_k(fake_engine, tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text(POLICY_TXT, encoding="utf-8")
    await ingest.build_kb_single_file(str(doc))

    results = await ingest.kb_search("食堂 营业", top_k=2)
    assert 1 <= len(results) <= 2, f"应检索到结果，实际 {len(results)}"
    assert all("content" in r and "label" in r for r in results)


# ==================== 脏数据 / 参数校验 ====================
@pytest.mark.asyncio
async def test_search_empty_query_raises(fake_engine):
    with pytest.raises(ValueError):
        await ingest.kb_search("   ")


def test_collect_doc_files_ignores_unsupported(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "a.log").write_text("log", encoding="utf-8")

    files, errors = ingest._collect_doc_files(tmp_path)
    assert [f.suffix for f in files] == [".pdf", ".txt"]