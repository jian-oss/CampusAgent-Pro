import json
import faiss
from pathlib import Path
from campus_agent.settings import KB_INDEX_DIR

def load_faiss_store(store_dir: Path):
    """从磁盘恢复faiss索引 + 原始corpus文本，供提问直接使用"""
    store_dir = Path(store_dir)
    index_file = store_dir / "index.index"
    docs_file = store_dir / "docs.json"

    if not (index_file.exists() and docs_file.exists()):
        raise FileNotFoundError("faiss存储文件缺失，请先build_index生成")

    # 1.加载faiss向量索引
    faiss_index = faiss.read_index(str(index_file))

    # 2.加载原始corpus：[(content, label)]，和build_index输入格式一模一样
    with open(docs_file, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    if len(corpus) != faiss_index.ntotal:
        raise ValueError(f"数量不匹配：向量{faiss_index.ntotal}，文档{len(corpus)}")

    print(f"从磁盘恢复知识库，向量总数:{faiss_index.ntotal}, 文本块总数:{len(corpus)}")
    return faiss_index, corpus

# --------使用--------
if __name__ == "__main__":
    faiss_index, corpus = load_faiss_store(KB_INDEX_DIR)

    print("corpus类型：", type(corpus))
    if corpus:
        print("\n第一条文本片段：")
        doc = corpus[0]
        print(doc["content"][:200])   # 取文本
        print("来源标签：", doc["label"]) # 取来源
        print("分块seq：", doc["seq"])
