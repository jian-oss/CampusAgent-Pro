"""
文本切分模块
    - split_text():         纯函数，单段文本 → 切块列表（供工程管线直接调用）
    - split_text_chunk():   高层入口，文件/文件夹 → list[(文件名, 切块列表)]
"""
import re
import logging
from pathlib import Path
from typing import Union, List, Tuple
from campus_agent.settings import KB_CHUNK_SIZE, KB_CHUNK_OVERLAP
from campus_agent.utils.text_cleaner import clean_text

logger = logging.getLogger(__name__)


class TextSplitError(Exception):
    """文本切分环节专属业务异常，附带现场上下文信息"""

    def __init__(self, msg: str, raw_text_len: int = 0, chunk_len: int = 0, overlap: int = 0):
        super().__init__(msg)
        self.msg = msg
        self.raw_text_len = raw_text_len
        self.chunk_len = chunk_len
        self.overlap = overlap


def split_text(text: str, chunk_len: int = KB_CHUNK_SIZE, overlap: int = KB_CHUNK_OVERLAP) -> List[str]:
    """
    纯函数：分层文本切片：段落→句子优先切割，整句级重叠，无分句自动降级字符滑动切割
    :param text: 已清洗的文本字符串
    :param chunk_len: 单块最大字符长度
    :param overlap: 目标重叠字符长度
    :return: 文本块列表
    """
    # ---------- 参数校验 ----------
    if not isinstance(text, str):
        raise TextSplitError("参数 text 必须为字符串类型")
    if not isinstance(chunk_len, int) or chunk_len <= 100:
        raise TextSplitError("chunk_len 必须为大于100的整数")
    if not isinstance(overlap, int) or not (0 <= overlap < chunk_len):
        raise TextSplitError("overlap 合法区间：0 ≤ overlap < chunk_len")

    # ---------- 短文档/空文档直接返回 ----------
    if not text:
        logger.warning("待切分文本为空字符串，直接返回空列表")
        return []
    if len(text) <= chunk_len:
        stripped = text.strip()
        return [stripped] if stripped else []

    # ---------- 预处理：按段落切分 ----------
    paragraphs = [p for p in text.split("\n") if p]

    # ---------- 中文分句规则：句号、问号、感叹号、分号 ----------
    seg_pattern = re.compile(r"([。！？；])")
    sentence_list: List[str] = []
    for para in paragraphs:
        parts = seg_pattern.split(para)
        for i in range(0, len(parts) - 1, 2):
            sent = f"{parts[i].strip()}{parts[i+1]}"
            if sent.strip():
                sentence_list.append(sent)

    # ---------- 没有可识别的完整句子，降级为原生字符滑动切分 ----------
    if not sentence_list:
        chunks = _char_slide_split(text, chunk_len, overlap)
        logger.info(f"未识别规范分句，降级字符切分，生成切块数量：{len(chunks)}")
        return chunks

    # ---------- 整句累加逼近 chunk_len，携带 overlap 回溯 ----------
    chunks: List[str] = []
    ptr = 0
    total = len(sentence_list)

    while ptr < total:
        buf: List[str] = []
        cur_len = 0
        cursor = ptr
        # 累加句子，逼近设定长度上限
        while cursor < total and cur_len < chunk_len:
            sent = sentence_list[cursor]
            slen = len(sent)
            # 单个句子本身超长，单独截断处理
            if slen > chunk_len:
                if buf:
                    chunks.append("".join(buf))
                    buf.clear()
                    cur_len = 0
                    ptr = cursor
                    continue
                chunks.append(sent[:chunk_len])
                cursor += 1
                ptr = cursor
                continue
            buf.append(sent)
            cur_len += slen
            cursor += 1

        chunks.append("".join(buf))

        # 向前回溯句子，凑够目标重叠长度
        acc = 0
        back_cnt = 0
        for idx in range(cursor - 1, ptr - 1, -1):
            acc += len(sentence_list[idx])
            back_cnt += 1
            if acc >= overlap:
                break
        ptr = max(ptr + 1, cursor - back_cnt)

    # ---------- 过滤过短无效碎片文本 ----------
    min_thresh = int(chunk_len * 0.2)
    final_chunks = [s for s in chunks if len(s.strip()) >= min_thresh]
    logger.info(
        f"分句切分完成：原始句子数 {total}，初步切块 {len(chunks)}，过滤后有效切块 {len(final_chunks)}"
    )
    return final_chunks


def split_text_chunk(
    input_path: Union[str, Path],
    chunk_len: int = KB_CHUNK_SIZE,
    overlap: int = KB_CHUNK_OVERLAP,
) -> List[Tuple[str, List[str]]]:
    """
    高层入口：加载文件/文件夹 → 清洗 → 逐文件切块
    :param input_path: 文件绝对路径 或 文件夹绝对路径（仅扫描一层）
    :param chunk_len: 单块最大字符长度
    :param overlap: 目标重叠字符长度
    :return: list[(文件名, 切块列表)]，空文件/无有效块自动跳过
    """
    result: List[Tuple[str, List[str]]] = []
    # 1. 加载 + 清洗：返回 list[(文件名, 清洗后文本)]
    for filename, cleaned_text in clean_text(input_path):
        # 2. 纯函数切块
        chunks = split_text(cleaned_text, chunk_len=chunk_len, overlap=overlap)
        if not chunks:
            logger.warning(f"文件 {filename} 切块后无有效文本，跳过")
            continue
        result.append((filename, chunks))
        logger.info(f"文件 {filename} 切块完成，生成 {len(chunks)} 块")
    return result


def _char_slide_split(text: str, chunk_len: int, overlap: int) -> List[str]:
    """兜底方案：无规范标点时使用传统字符滑动切分"""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_len, text_len)
        chunks.append(text[start:end])
        start = end - overlap
    return chunks