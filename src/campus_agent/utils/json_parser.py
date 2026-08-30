# src/campus_agent/utils/json_parser.py
import re
import json
from typing import Optional, Any
import logging

logger = logging.getLogger(__name__)


def markdown_json_codeblock(text)->str:
    text = text.strip()
    pattern = r"```(?:json)?\n?([\s\S]*?)```"
    new_text = re.search(pattern,text)
    if new_text:
        return new_text.group(1).strip()
    return text

def auto_fix_json_str(text)->str:
    clean_data = markdown_json_codeblock(text)
    new_data = clean_data.strip().strip('"').strip("'")
    left = new_data.find("{")
    right = new_data.rfind("}")
    if left != -1 and right != -1 and right > left:
        text = new_data[left:right+1]
    else:
        text = json.dumps({"type": "final_answer", "content": new_data}, ensure_ascii=False)
    return text

def parse_llm_json(raw_text:str)->Optional[dict[str,Any]]:
    fix_data = auto_fix_json_str(raw_text)
    try:
        data = json.loads(fix_data)
        if isinstance(data, dict):
            return data
        return None
    except json.JSONDecodeError:
        logger.warning(f"json解析错误，原始文本：{raw_text[:200]}")
        return None
    except Exception as e:
        logger.error(f"json解析出现异常,{e}")
        return None