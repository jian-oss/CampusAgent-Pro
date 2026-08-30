"""
本地 FAISS 向量库（工程化版本）
    - 增量追加：add_documents 在已有索引上追加，不再全量重建
    - 索引元数据：save_index 时输出 meta 文件（模型名/维度/时间），load_index 校验兼容性
    - 混合检索：向量语义召回 + 中文关键词兜底
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

# 中国大陆网络访问 HuggingFace 官方节点经常超时，强制使用 hf-mirror.com 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 关键：禁用 Xet 存储。否则模型权重文件会被 302 重定向到 us.aws.cdn.hf.co（国内经常连接超时）
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# 加大下载/校验超时时间（秒），避免大文件下载中途失败
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import faiss
import numpy as np
from campus_agent.settings import KB_TOP_K
from sentence_transformers import SentenceTransformer  # noqa: E402 必须在环境变量设置之后再导入

logger = logging.getLogger(__name__)


class FaissStoreError(Exception):
    """向量库业务异常，附带可读中文信息"""


class IndexIncompatibleError(FaissStoreError):
    """索引与当前 embedding 模型不兼容"""


class LocalFaissRNG:
    """本地 FAISS 向量库（全部同步方法，异步由调用方包装 to_thread）"""

    def __init__(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        # 若项目本地 models/<模型名>/ 目录存在对应权重，则优先离线加载
        local_model_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models", embed_model_name
        )
        if os.path.exists(local_model_dir) and os.path.isdir(local_model_dir):
            embed_model_name = local_model_dir
            logger.info(f"检测到本地模型，使用离线模式：{local_model_dir}")

        try:
            self._model = SentenceTransformer(embed_model_name)
        except Exception as e:
            raise FaissStoreError(
                f"Embedding 模型加载失败：{embed_model_name}。"
                f"请检查网络（默认走 hf-mirror）或先手动下载模型到 models/ 目录。原始错误：{e}"
            ) from e

        # 记录模型的显示名（用于索引元数据与兼容性校验）
        self._model_name = os.path.basename(embed_model_name)

        self.index: Optional[faiss.Index] = None
        self.document: List[Dict[str, Any]] = []
        # 记录索引元数据（保存 / 加载时校验）
        self.meta: Dict[str, Any] = {}

    # ==================== 构建 / 追加 ====================
    def build_index(self, corpus_text: List[Tuple[str, str]]) -> None:
        """全量重建索引（等价于先清空再 add_documents）"""
        self.clear()
        self.add_documents(corpus_text)

    def add_documents(self, corpus_text: List[Tuple[str, str]]) -> int:
        """增量追加文档块到已有索引

        :param corpus_text: [(content, label), ...]
        :return: 本次成功追加的条数
        """
        if not corpus_text:
            logger.warning("知识库为空，跳过索引建立")
            return 0

        # 过滤空内容，防御脏数据
        valid_items = [(c, lbl) for c, lbl in corpus_text if c and c.strip()]
        if not valid_items:
            logger.warning("过滤后知识库为空，跳过索引建立")
            return 0

        new_vecs = self._model.encode(
            [c for c, _ in valid_items], convert_to_numpy=True
        )
        new_vecs = np.asarray(new_vecs, dtype=np.float32)

        if self.index is None:
            # 首次建立索引
            faiss.normalize_L2(new_vecs)# type: ignore
            self.index = faiss.IndexFlatL2(new_vecs.shape[1])
            self.index.add(new_vecs)# type: ignore
            start = 0
        else:
            # 增量追加：验证维度一致
            if new_vecs.shape[1] != self.index.d:
                raise FaissStoreError(
                    f"追加向量维度 {new_vecs.shape[1]} 与现有索引维度 {self.index.d} 不一致，拒绝追加"
                )
            faiss.normalize_L2(new_vecs)# type: ignore
            self.index.add(new_vecs)# type: ignore
            start = len(self.document)

        for i, (content, label) in enumerate(valid_items):
            self.document.append({"content": content, "label": label, "seq": start + i})

        # 维护索引元数据
        self.meta = {
            "model": self._model_name,
            "dim": self.index.d if self.index is not None else 0,
            "total": len(self.document),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        logger.info(f"知识库当前共 {len(self.document)} 条分块")
        self._fill_document_grams()
        return len(valid_items)

    def is_valid(self) -> bool:
        """判断faiss索引是否有效、有数据"""
        if self.index is None:
            return False
        return self.index.ntotal > 0

    def clear(self) -> None:
        """清空内存索引与文档"""
        self.index = None
        self.document = []
        self.meta = {}

    # ==================== 检索 ====================
    def full2half(self, s: str) -> str:
        """全角字符转半角"""
        ret = []
        for ch in s:
            code = ord(ch)
            if code == 12288:  # 全角空格
                ret.append(chr(32))
            elif 65281 <= code <= 65374:  # 全角可见字符
                ret.append(chr(code - 65248))
            else:
                ret.append(ch)
        return "".join(ret)

    def score_clean(self,t:str):
        s = self.full2half(t).lower()
        drop_char = set("，。、；：？！‘’“”（）《》【】……——\t\r\n ")
        buf = []
        for c in s:
            if c not in drop_char:
                buf.append(c)
        return "".join(buf)

    def build_gram_dict(self, s: str) -> dict[str, int]:
        """输入score_clean清洗完毕的字符串，生成2~6 gram字典 {gram:权重}"""
        gram_weight = {}
        max_n = 6
        en = len(s)
        for n in range(2, max_n + 1):
            if en < n:
                continue
            w = n - 1
            for i in range(en - n + 1):
                g = s[i:i + n]
                if g not in gram_weight or gram_weight[g] < w:
                    gram_weight[g] = w
        return gram_weight

    def _fill_document_grams(self):
        """对内存中self.document所有条目，内存预计算grams，不写磁盘"""
        for doc in self.document:
            clean_txt = self.score_clean(doc["content"])
            doc["grams"] = self.build_gram_dict(clean_txt)

    def search(self, query: str, top_k: int = KB_TOP_K) -> List[Dict[str, Any]]:
        """混合检索：向量语义 + 预计算n‑gram关键字兜底，保证中文政策文档不漏召回"""
        if top_k <= 0:
            raise FaissStoreError("top_k 必须为正整数")
        if self.index is None or self.index.ntotal == 0 or not self.document:
            logger.warning("索引为空，无法检索")
            return []

        # --------向量部分不变--------
        query_vecs = self._model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vecs)
        dists, ind = self.index.search(query_vecs.astype(np.float32), max(top_k * 4, 20))

        semantic_scores: Dict[int, float] = {}
        for i, idx in enumerate(ind[0]):
            if 0 <= idx < len(self.document):
                d = float(dists[0][i])
                cos = max(0.0, 1.0 - d * d / 2.0)
                semantic_scores[idx] = cos

        # --------query侧处理gram（每次请求）--------
        q_clean = self.score_clean(query)
        query_grams = self.build_gram_dict(q_clean)
        total_query_w = sum(query_grams.values())

        ranked = []
        for idx, doc in enumerate(self.document):
            sem = semantic_scores.get(idx, 0.0)
            if total_query_w <= 0:
                key_sim = 0.0
            else:
                doc_grams = doc.get("grams", {})
                common = set(query_grams.keys()) & set(doc_grams.keys())
                hit_w = sum(query_grams[g] for g in common)
                key_sim = hit_w / total_query_w

            # 融合：向量0.8权重，关键字最大0.45
            score = sem * 0.8 + key_sim * 0.45

            if score > 0.12:
                ranked.append((score, idx))

        ranked.sort(key=lambda x: x[0], reverse=True)
        # 返回副本，剔除内部grams字段，避免对外暴露内部检索用数据
        out = []
        for _, idx in ranked[:top_k]:
            src_doc = self.document[idx]
            safe_item = {k: v for k, v in src_doc.items() if k != "grams"}
            out.append(safe_item)
        return out

    # ==================== 持久化 ====================
    def _meta_path(self, index_path: str) -> str:
        """元数据文件与索引文件同目录同名，后缀 .meta.json"""
        return f"{index_path}.meta.json"

    def save_index(self, index_path: str = "faiss_index.index", doc_path: str = "docs.json") -> bool:
        """保存索引 + 文档元数据 + 模型元数据到磁盘

        :param index_path: faiss 索引文件路径
        :param doc_path:   文档块 JSON 文件路径
        :raises FaissStoreError: 索引为空或保存失败
        """
        if self.index is None or self.index.ntotal == 0:
            raise FaissStoreError("本地索引库为空，无可保存内容")

        # 确保目录存在
        parent = os.path.dirname(os.path.abspath(index_path))
        os.makedirs(parent, exist_ok=True)
        if os.path.dirname(os.path.abspath(doc_path)):
            os.makedirs(os.path.dirname(os.path.abspath(doc_path)), exist_ok=True)

        # 先写临时文件再原子替换，避免中途崩溃产生半成品
        tmp_index = f"{index_path}.tmp"
        try:
            faiss.write_index(self.index, tmp_index)
            os.replace(tmp_index, index_path)
        except Exception as e:
            # 本次保存出错，清理本次产生的临时文件
            if os.path.exists(tmp_index):
                os.remove(tmp_index)
            raise e

        # 保存磁盘时剔除grams，grams只驻留内存，不持久化
        docs_for_save = []
        for d in self.document:
            item = {k: v for k, v in d.items() if k != "grams"}
            docs_for_save.append(item)
        with open(doc_path, "w", encoding="utf-8") as f:
            json.dump(docs_for_save, f, ensure_ascii=False, indent=2)

        with open(self._meta_path(index_path), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

        logger.info(f"索引已保存：{index_path}（{len(self.document)} 条）")
        return True

    def load_index(self, index_path: str = "faiss_index.index", doc_path: str = "docs.json") -> bool:
        """从磁盘加载索引；校验索引元数据与当前模型是否兼容，不兼容则拒绝加载

        :raises FaissStoreError: 索引文件缺失/损坏
        :raises IndexIncompatibleError: 模型或维度不兼容
        """
        if not os.path.exists(index_path):
            raise FaissStoreError(f"索引文件不存在：{index_path}")

        # 1. 模型兼容性校验（元数据存在时）
        meta_file = self._meta_path(index_path)
        if os.path.exists(meta_file):
            with open(meta_file, "r", encoding="utf-8") as f:
                saved_meta = json.load(f)
            saved_model = saved_meta.get("model", "")
            cur_model = self._model_name
            if saved_model and saved_model != cur_model:
                raise IndexIncompatibleError(
                    f"索引由模型 [{saved_model}] 构建，当前加载模型为 [{cur_model}]，"
                    f"向量空间不兼容。请使用相同模型重建索引，或提供匹配的模型路径。"
                )
            self.meta = saved_meta
        else:
            self.meta = {"legacy": True}
            logger.warning("未找到 meta 文件，跳过兼容性校验（旧版索引）")

        # 2. 加载索引
        idx = faiss.read_index(index_path)

        # 3. 维度校验：索引维度必须等于当前模型输出维度
        expected_dim = self._model.get_embedding_dimension()
        if idx.d != expected_dim:
            raise IndexIncompatibleError(
                f"索引维度 {idx.d} 与当前模型输出维度 {expected_dim} 不一致，拒绝加载"
            )

        # 4. 加载文档块
        if not os.path.exists(doc_path):
            raise FaissStoreError(f"文档文件不存在：{doc_path}")
        with open(doc_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        if not isinstance(docs, list):
            raise FaissStoreError("docs.json 格式错误：应为 JSON 数组")
        if idx.ntotal != len(docs):
            logger.warning(
                f"索引条目数 {idx.ntotal} 与文档块数 {len(docs)} 不一致，"
                f"可能存在历史脏数据，请考虑重建索引"
            )

        self.index = idx
        self.document = docs
        self._fill_document_grams()  # 新增这一行，内存生成grams
        logger.info(f"成功加载本地索引：{index_path}（{len(self.document)} 条）")
        return True

