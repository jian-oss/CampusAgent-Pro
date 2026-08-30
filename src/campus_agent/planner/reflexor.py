import logging
from campus_agent.llm.client import chat_completion
from campus_agent.utils.json_parser import parse_llm_json
from campus_agent.settings import DEFAULT_TEMPERATURE

logger = logging.getLogger(__name__)

async def reflection_check(user_query:str,answer:str|None,evidence:str="")->dict:
    default = {"is_correct":True,"feedback":"","new_query":user_query}
    if not user_query or not answer or not str(answer).strip():
        return default
    reflect_prompt = """你是评审专家。请对照【知识库原文证据】检查回答是否完整准确满足用户问题。
    证据：{evidence}。
    输出纯JSON（禁止markdown）：
    {{"is_correct": true或false, "feedback": "错误描述，若正确填空字符串", "new_query": "修正后的检索查询，若正确填空字符串"}}
    用户问题：{query}
    当前回答：{answer}""".format(evidence=evidence or "（无）",query=user_query,answer=answer)
    try:
        message = [{"role":"system","content":reflect_prompt}]
        response = await chat_completion(message,DEFAULT_TEMPERATURE)
        data = parse_llm_json(response)
        data = data or {}
        return {
            "is_correct":bool(data.get("is_correct",True)),
            "feedback":str(data.get("feedback","")),
            "new_query":str(data.get("new_query","")) or user_query,
        }
    except Exception as e:
        logger.error(f"反思发生异常:{e},使用原来的回答")
        return default


