from campus_agent.llm.client import chat_completion
from campus_agent.utils.json_parser import parse_llm_json
import logging
from typing import Any

logger = logging.getLogger(__name__)

async def planning_step(user_query: str,) -> dict[str, Any]:
    default = {"need_plan":False,"sub_task":[]}
    # 太短的问题没有拆分必要（如"查课表"）；长问题才交给规划器判断是否拆分
    if not user_query or len(user_query) < 6:
        return default
    plan_prompt = """现在你是任务规划器，将用户复杂的任务分解成有序的子任务。
    输出严格的JSON文本格式(禁止markdown格式，禁止字符串化的数组)：
    {{"need_plan":true or false,"sub_task":["子任务1","子任务2","子任务3"]}}
    规则：简单问题不需要拆分，子任务最多四个;每个子任务必须是单独的检索/回答的指令。
    用户问题：{query}""".format(query=user_query)
    try:
        message = [{"role":"user","content":plan_prompt}]
        response = await chat_completion(message,0.1)
        data = parse_llm_json(response) if response else None
        data = data or {}
        wants= bool(data.get("need_plan",False))
        task = data.get("sub_task",[])
        if not isinstance(task,list):
            return default
        task = [str(t).strip() for t in task if str(t).strip()]
        if not wants or len(task)<=1:
            return default
        return {"need_plan":True,"sub_task":task[:4]}
    except Exception as e:
        logger.error(f"规划任务失败，按不拆分处理{e}")
        return default

