
import logging
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from docx import Document
from pathlib import Path
from docx.opc.exceptions import PackageNotFoundError
from typing import Union
from campus_agent.settings import KB_SUPPORTED_SUFFIXES

logger = logging.getLogger(__name__)

#======================配置常量============
MAX_FILE_SIZE = 200 * 1024 * 1024
MAX_TEXT_CHAR = 4_000_000
#========================================

def load_document(file_path: str) :
    """
        加载PDF、docx、txt普通电子文档
        扫描PDF的OCR功能已禁用，Python3.12暂不支持paddlepaddle
        :param file_path: 文件路径
        :return: 原始未清洗长文本
        """
    file_path= Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path.resolve()}")
    if not file_path.is_file():
        raise IOError(f"路径不是合法文件：{file_path.resolve()}")

    file_size = file_path.stat().st_size
    if file_size > MAX_FILE_SIZE:
        msg = f"文件[{file_path.name}]过大({file_size/1024/1024:.1f})MB,最大仅支持({MAX_FILE_SIZE/1024/1024:.1f})MB"
        logger.error(f"文件过大：{msg}")
        raise IOError(f"文件内容过大：{msg}")

    suffix = file_path.suffix.lower()
    if suffix not in KB_SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件格式{suffix}")
    text = ""

    if suffix == ".txt":
        raw_bytes = file_path.read_bytes()
        decode_ok = False
        content = ""
        for enc in ("utf-8", "gb2312", "gbk"):
            try:
                content = raw_bytes.decode(enc)
                decode_ok = True
                break
            except UnicodeDecodeError:
                continue
        if not decode_ok:
            content = raw_bytes.decode("utf-8",errors = "ignore")
        text = content

    elif suffix == ".pdf":
        try:
            reader = PdfReader(str(file_path))
            page_text = []
            for page in reader.pages:
                page = page.extract_text()
                if page:
                    page_text.append(page)
            text = "\n".join(page_text)
        except PdfReadError as e:
            logger.error(f"PDF读取失败，损坏或者加密 file = {file_path.name}")
            raise IOError(f"PDF损坏/加密，无法读取：{file_path.name}") from e

    elif suffix == ".docx":
        try:
            doc = Document(str(file_path))
            content_list = []
            for para in doc.paragraphs:
                if para.text.strip():
                    content_list.append(para.text)

            for table in doc.tables:
                for row in table.rows:
                    row_cells = [cell.text for cell in row.cells]
                    content_list.append("|".join(row_cells))
            text = "\n".join(content_list)
        except PackageNotFoundError as e:
            logger.error(f"docx文件损坏 file = {file_path.name},err:{e}")
            raise IOError(f"docx文件损坏：{file_path.name}") from e
    if len(text) > MAX_TEXT_CHAR:
        logger.warning(f"文档{file_path.name}文本过长，原始字符：{len(text)},执行截断")
        text = text[:MAX_TEXT_CHAR]
    return text

def batch_load_document(file_list:list[Path|str]):
    """
   批量读取文档，单个文件异常只跳过，不会中断整个流程
   :param file_list: 文件路径列表
   :return: list[(文件名, 文档文本)]，失败的文件直接丢弃
   """
    success_result = []
    for fp in file_list:
        try:
            doc_text = load_document(str(fp))
            fp_path = Path(fp)
            if not doc_text.strip():
                logger.warning(f"文件 {fp_path.name} 提取文本为空，跳过")
                continue
            success_result.append((fp_path.name, doc_text))
            logger.info(f"读取成功：{fp_path.name}，文本长度：{len(doc_text)}")
        except FileNotFoundError as e:
            logger.warning(f"跳过文件：{e}")
        except ValueError as e:
            logger.warning(f"跳过文件：{e}")
        except IOError as e:
            logger.warning(f"跳过文件：{e}")
        except Exception as e:
            logger.exception(f"未知异常，跳过文件{e}")
    return success_result
def load_from_path(input_path: Union[str, Path]) -> list[tuple[str, str]]:
    """
    ✨统一对外入口：支持【单个文件绝对路径】 OR 【文件夹绝对路径】
    - 如果传入文件：只加载这一个文件
    - 如果传入文件夹：自动扫描文件夹内 *.txt *.pdf *.docx，不递归子文件夹
    返回统一格式 list[(文件名,文本)]；出错/空文本文件自动跳过
    """
    p = Path(input_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"路径不存在：{p}")

    if p.is_file():
        # 传入单个文件
        return batch_load_document([p])
    elif p.is_dir():
        # 传入文件夹，筛选支持后缀
        support_suffix = KB_SUPPORTED_SUFFIXES
        file_paths = []
        for item in p.iterdir():
            if item.is_file() and item.suffix.lower() in support_suffix:
                file_paths.append(item)
        logger.info(f"扫描文件夹 {p}，找到待加载文件数量：{len(file_paths)}")
        return batch_load_document(file_paths)
    else:
        raise ValueError(f"路径既不是文件也不是文件夹: {p}")

if __name__ =="__main__":
    file_path = "C:/Users/Lenovo/Desktop/【20260811二版校对】五邑大学学生手册（2026版） 2026.8.11 .docx"
    # 重点！包装成列表
    results = batch_load_document([file_path])
    for name, content in results:
        print(f"====={name}=====")
        print(content[:10000]) #打印前500字符预览



