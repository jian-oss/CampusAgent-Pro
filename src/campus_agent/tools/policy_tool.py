"""校园知识库政策检索工具"""
import json
from campus_agent.vector_store.faiss_store import LocalFaissRNG
class SearchCampusAgent:
    def __init__(self, seg= None):
        self._last_tool_raw = ""
        # 复用外部传入的共享索引实例，避免各自建一份空索引导致查不到语料
        self.seg = seg if seg is not None else LocalFaissRNG()

    def search_policy(self, query: str, top_k: int):
        if not self.seg.is_valid():
            return {"retrieval_docs": [], "hint": "知识库索引未就绪"}
        if not isinstance(query, str):
            return "输入的问题格式错误"
        if not isinstance(top_k, int) or top_k <= 0:
            return "top_k格式错误"

        match_result = self.seg.search(query, top_k)

        if not match_result:
            self._last_tool_raw = ""
            return "没有检索到相似的语料"

        raw = json.dumps(match_result[:top_k], ensure_ascii=False)
        self._last_tool_raw = raw
        return raw
