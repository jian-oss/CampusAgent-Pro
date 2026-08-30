from campus_agent.vector_store.faiss_store import LocalFaissRNG
def test_faiss_mixed_retrieval():
    """测试FaissStore混合检索（向量+预计算n‑gram关键字）"""
    # 修改为你真实导入路径

    # 1.构造测试知识库
    test_corpus = [
        ("设备管理办法，本办法用于规范校内各类设备采购与维护流程。", "制度文档A"),
        ("校园网络管理条例，规定校园WiFi接入以及网络安全相关要求。", "制度文档B"),
        ("学生奖助学金评审实施细则，用于指导奖助学金申请评定工作。", "制度文档C"),
    ]

    store = LocalFaissRNG(embed_model_name="all-MiniLM-L6-v2")
    store.build_index(test_corpus)

    print("="*60)
    print("1.查看内存doc是否生成grams（内部字段）")
    for d in store.document:
        print(f"label:{d['label']}, has grams: {'grams' in d}, gram数量:{len(d.get('grams',{}))}")

    print("\n"+"="*60)
    # 测试query：偏向关键词命中，embedding模型对中文弱
    test_queries = [
        "设备管理办法",
        "校园网络安全",
        "奖助学金怎么申请",
    ]

    for q in test_queries:
        print(f"\n【Query】{q}")
        res = store.search(q, top_k=2)
        for rank, item in enumerate(res):
            print(f"  rank{rank+1} label={item['label']} content={item['content'][:40]}...")
            # 断言对外返回不携带grams
            assert "grams" not in item, "对外返回结果不应该包含grams字段！"

    print("\n"+"="*60)
    print("2.测试保存&加载磁盘（grams不会存入磁盘）")
    import tempfile
    import os
    tmp_dir = tempfile.mkdtemp()
    idx_path = os.path.join(tmp_dir, "test.index")
    doc_path = os.path.join(tmp_dir, "test_docs.json")

    # 保存
    store.save_index(index_path=idx_path, doc_path=doc_path)
    # 检查磁盘json，确认没有grams
    import json
    with open(doc_path,"r",encoding="utf‑8") as f:
        disk_docs = json.load(f)
    for d in disk_docs:
        assert "grams" not in d, "磁盘docs.json不允许存在grams字段"
    print("✅磁盘文件校验通过：docs.json不存在grams")

    # 重新加载实例
    store2 = LocalFaissRNG(embed_model_name="all-MiniLM-L6-v2")
    store2.load_index(index_path=idx_path, doc_path=doc_path)
    # load之后内存自动重新生成grams
    assert "grams" in store2.document[0]
    print("✅load_index后内存自动重建grams成功")

    # 加载后查询验证可用
    res2 = store2.search("设备管理办法", top_k=1)
    assert len(res2)>=1
    print(f"✅加载后检索正常，命中label={res2[0]['label']}")

    # 清理临时文件
    import shutil
    shutil.rmtree(tmp_dir)
    print("\n🎉全部测试通过")


if __name__ == "__main__":
    test_faiss_mixed_retrieval()