"""
文本清洗模块
    - clean_text_string(): 纯函数，清洗单段文本字符串（供切分/索引调用）
    - clean_text():        高层入口，加载文档 → 逐文件清洗，返回 list[(文件名, 清洗后文本)]
"""
import re
import logging
from typing import List, Tuple, Union
from pathlib import Path
from campus_agent.doc_loader.load_document import load_from_path

logger = logging.getLogger(__name__)


def clean_text_string(text: str) -> str:
    """
    纯函数：对单段文本执行全量清洗规则
    :param text: 原始文本字符串
    :return: 清洗后的文本；空输入返回 ''
    """
    if not text:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. 剔除控制字符（保留 \t \n \r）
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    # 2. 移除 \r（统一换行符为 \n）
    text = text.replace('\r', '')
    # 3. 删除独立的"第 N 页 / Page N"页眉页脚行
    text = re.sub(r"^\s*(第\s*\d+\s*页|Page\s*\d+)\s*$", "", text, flags=re.MULTILINE)
    # 4. 删除引用标注 [1] [2] ...
    text = re.sub(r"\[\d+]", "", text)
    # 5. 删除分隔线（连续 - = — 三字符以上）
    text = re.sub("[-=—]{3,}", "", text)
    # 6. 中英文/数字之间的硬换行合并为空格（消除 PDF 每行断句）
    text = re.sub(r'(?<=[\u4e00-\u9fa5a-zA-Z0-9])\n(?=[\u4e00-\u9fa5a-zA-Z0-9])', ' ', text)
    # 7. 压缩连续空格 / 全角空格 / Tab
    text = re.sub("[ \t\u3000]+", " ", text)
    # 8. 行尾多余空格
    text = re.sub(r"\n +", "\n", text)
    text = re.sub(r"\n\n +", "\n\n", text)
    # 9. 行首缩进空格
    text = re.sub(r"^\s+", "", text, flags=re.MULTILINE)
    # 10. 压缩 3 个以上连续换行为 2 个（段落分隔）
    text = re.sub("\n{3,}", "\n\n", text)
    text = text.strip()
    return text


def clean_text(input_path: Union[str, Path]) -> List[Tuple[str, str]]:
    """
    高层入口：加载文件/文件夹 → 逐文件执行清洗
    :param input_path: 文件绝对路径 或 文件夹绝对路径（仅扫描一层）
    :return: list[(文件名, 清洗后文本)]，空文本文件自动跳过
    """
    result: List[Tuple[str, str]] = []
    for filename, raw_text in load_from_path(input_path):
        text = clean_text_string(raw_text)
        if not text:
            logger.warning(f"文件 {filename} 清洗后为空，跳过")
            continue
        result.append((filename, text))
        logger.info(f"清洗完成：{filename}，清洗后长度 {len(text)}")
    return result