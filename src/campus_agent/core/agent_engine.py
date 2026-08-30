"""
CampusAgent 核心调度引擎：对话循环、工具解析、参数校验、多轮工具调用控制
"""
from pathlib import Path
import asyncio
from campus_agent.vector_store.faiss_store import LocalFaissRNG
from typing import List, Dict, Any, Tuple, Callable,Awaitable,Optional
from campus_agent.utils.logger_config import logger
from campus_agent.utils.json_parser import parse_llm_json
from campus_agent.tools.course_tool import query_class_course_schedule
from campus_agent.tools.score_tool import calculate_score_average
from campus_agent.tools.policy_tool import SearchCampusAgent
from campus_agent.settings import MAX_TOOL_CALL_ROUND, DEFAULT_TEMPERATURE,MAX_REFLECT_ROUND
from campus_agent.planner.reflexor import reflection_check
from campus_agent.planner.task_splitter import planning_step
from campus_agent.storage.memory_store import MemoryStore
from campus_agent.settings import KB_TOP_K, KB_INDEX_DIR

class CampusAgent:
    def __init__(
        self,
        corpus: List[Tuple[str, str]],
        llm_func: Callable[[list[dict], float], Awaitable[Optional[str]]],
        memory: Optional[MemoryStore] = None,
        session_id: str = "default",
        seg: Optional[LocalFaissRNG] = None,
    ) -> None:
        self.corpus = corpus
        self.max_tool_round = MAX_TOOL_CALL_ROUND
        self.history_chat: List[Dict[str, str]] = []
        self.llm_client = llm_func
        self.memory: Optional[MemoryStore] = memory
        self.session_id = session_id
        self.max_plan_round = MAX_REFLECT_ROUND
        # 优先复用外部已加载的向量引擎（避免重复加载 embedding 模型 & 重复加载磁盘索引）
        if seg is not None:
            self.seg = seg
        else:
            self.seg = LocalFaissRNG()
            # 从 KB_INDEX_DIR 目录加载配套的 index.index + docs.json，
            # 与 ingest.py 的 kb_save/kb_load 使用同一套文件命名，保证链路一致
            index_path = str(Path(KB_INDEX_DIR) / "index.index")
            doc_path = str(Path(KB_INDEX_DIR) / "docs.json")
            try:
                self.seg.load_index(index_path, doc_path)
                logger.info(f"已从知识库加载索引：{index_path}")
            except Exception as e:
                if self.corpus:
                    self.seg.build_index(self.corpus)
                    self.seg.save_index(index_path, doc_path)
                else:
                    logger.warning(f"知识库为空，未构建索引，政策检索功能不可用:{e}")

        te = SearchCampusAgent(seg=self.seg)

        # 工具注册中心
        self.tools: Dict[str, Dict[str, Any]] = {
            "get_course": {
                "func": query_class_course_schedule,
                "desc": "get_course(place):查询指定班级/教室课表，place为班级名称字符串，必须调用工具禁止编造",
                "params_rule": {
                    "require": ["place"],
                    "place": {"type": str, "desc": "班级或教室名称"}
                }
            },
            "calc_grade_avg": {
                "func": calculate_score_average,
                "desc": "calc_grade_avg(scores):逗号分隔成绩字符串计算平均分，示例：80,90,85",
                "params_rule": {
                    "require": ["scores"],
                    "scores": {"type": str, "desc": "英文逗号隔开的分数"}
                }
            },
            "search_policy": {
                "func": te.search_policy,
                "desc": "search_policy(query, top_k=3):检索校园政策，query关键词，top_k返回条数",
                "params_rule": {
                    "require": ["query"],
                    "query": {"type": str},
                    "top_k": {"type": int, "default": KB_TOP_K}
                }
            }
        }

    def clear_chat_history(self) -> None:
        """清空对话历史记录（若启用了数据库记忆，同步清库）"""
        self.history_chat.clear()
        if self.memory is not None:
            self.memory.clear_session(self.session_id)
            logger.info(f"对话历史已清空（数据库 session={self.session_id}）")
        else:
            logger.info("对话历史已清空")

    def _append_chat(
        self,
        role: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_result: Optional[str] = None,
        persist: bool = True,
    ) -> None:
        """统一写入一条对话消息：内存列表 + （可选）数据库持久化。

        所有历史写入都走这里，保证内存与数据库永远一致。

        参数：
            persist=False 时仅写入内存，不写数据库。
            用于 planning / reflection 的【内部临时消息】——
            这些是 Agent 中间推理过程（拆分后的子任务、反思修正查询等），
            不是用户真实对话，写入数据库会污染多轮的记忆、
            把真实对话（如"我叫小明"）挤出上下文窗口。
        """
        self.history_chat.append({"role": role, "content": content})
        if self.memory is not None and persist:
            self.memory.append_message(
                self.session_id,
                role,
                content,
                tool_name=tool_name,
                tool_result=tool_result,
            )

    def validate_tool_arguments(self, tool_name: str, kwargs: Dict[str, Any]) -> Tuple[bool, str]:
        """工具入参合法性校验：必填项、参数类型校验"""
        tool_info = self.tools[tool_name]
        spec = tool_info["params_rule"]
        required_keys = spec["require"]

        for key, cfg in spec.items():
            if key != "require" and "default" in cfg and key not in kwargs:
                kwargs[key] = cfg["default"]

        # 校验必填参数
        missing_keys = [k for k in required_keys if k not in kwargs]
        if missing_keys:
            return False, f"缺失必填参数：{','.join(missing_keys)}"

        # 校验参数类型（数字类型做宽松转换，兼容模型输出字符串数字）
        for arg_key, arg_val in kwargs.items():
            if arg_key not in spec:
                continue
            expect_type = spec[arg_key]["type"]
            if expect_type is int and isinstance(arg_val, str) and arg_val.strip().isdigit():
                kwargs[arg_key] = int(arg_val.strip())
                arg_val = kwargs[arg_key]
            if not isinstance(arg_val, expect_type):
                return False, f"参数 {arg_key} 类型错误，预期 {expect_type.__name__}"
        return True, ""


    def call_tool(self, tool_name: str, kwargs: dict[str, Any]) -> str:
        if tool_name not in self.tools:
            return f"工具{tool_name}不存在"
        func = self.tools[tool_name]["func"]
        valid, msg = self.validate_tool_arguments(tool_name, kwargs)
        if not valid:
            return f"参数校验失败{msg}"
        try:
            return func(**kwargs)
        except TypeError:
            return f"解包失败{kwargs}，请正确减产参数格式"
        except Exception as e:
            logger.error(f"工具{tool_name}执行异常，{e}")
            return f"工具{tool_name}执行异常，{str(e)}"

    def build_system_prompt(self) -> str:
        """构造系统提示词"""
        tool_intro = "\n".join([f"{name}:{info['desc']}" for name, info in self.tools.items()])
        prompt = f"""
你是校园智能助手，必须调用内置工具获取真实数据，禁止自行编造信息。
可用工具列表：
{tool_intro}

输出强制规则：
1. 需要调用工具：仅输出JSON，格式固定{{"tool":"工具名","params":{{参数键值对}}}}
2. 无需工具直接输出自然语言最终回答
3. 禁止Markdown、多余文字、换行、解释话术
4. 课表、分数计算、政策查询必须调用对应工具，严禁瞎编数据
5. 示例（严格模仿）：
用户：奖学金申请条件是什么
助手：{{"tool":"search_policy","params":{{"query":"奖学金申请条件","top_k":3}}}}
用户：高一（三）班课表
助手：{{"tool":"get_course","params":{{"place":"高一（三）班"}}}}
用户：89,89,90,71 的平均分
助手：{{"tool":"calc_grade_avg","params":{{"scores":"89,89,90,71"}}}}
"""
        return prompt.strip()

    async def _run_single(self, user_query: str, clean_history: bool = True, persist: bool = True) -> str:
        """基础单轮 ToolCall 主循环（原 run 逻辑，含工具调用与最终答案生成）

        记忆模式（memory 不为空）下，clean_history=True 时清掉的是"本轮临时消息"，
        数据库里已持久化的历史窗口会重新加载，保证多轮记忆不丢。

        参数：
            persist=False 时本轮的 user/assistant/tool 消息仅写入内存，不写数据库。
            用于 planning / reflection 的内部中间过程，防止污染多轮记忆。
        """
        if clean_history:
            if self.memory is not None:
                self.history_chat = self.memory.load_window(self.session_id)
                logger.debug(f"重载历史窗口（session={self.session_id}，共{len(self.history_chat)}条）")
            else:
                self.history_chat.clear()
        self._append_chat("user", user_query, persist=persist)
        tool_round = 0
        system_content = self.build_system_prompt()
        while tool_round < self.max_tool_round:
            full_message = [{"role": "system", "content": system_content}] + self.history_chat
            llm_output = await self.llm_client(full_message, DEFAULT_TEMPERATURE)
            if llm_output is None:
                return "调用大模型服务失败，请稍后再试"
            cmd = parse_llm_json(llm_output)
            if not (isinstance(cmd, dict) and cmd.get("tool") in self.tools):
                self._append_chat("assistant", llm_output, persist=persist)
                return llm_output
            tool_name = cmd["tool"]
            params = cmd.get("params", {})
            if not isinstance(params, dict):
                tool_round += 1
                self._append_chat("assistant", llm_output, persist=persist)
                self._append_chat(
                    "user",
                    f"错误：工具{tool_name}的params必须是JSON对象（字典），你输出的是：{params}。请重新输出正确格式。",
                    persist=persist,
                )
                continue
            tool_round += 1
            logger.info(f"执行工具{tool_name},轮次{tool_round}/{self.max_tool_round},参数：{params}")
            tool_result = self.call_tool(tool_name, params)
            self._append_chat("assistant", llm_output, persist=persist)
            self._append_chat(
                "user",
                f"工具:{tool_name},执行的结果:{tool_result}\n请根据以上内容回答用户原始问题，信息不足可继续调用工具",
                tool_name=tool_name, tool_result=tool_result,
                persist=persist,
            )

        # ===== 达到最大工具轮次：强制生成最终回答 =====
        stop_tip = "\n当前已达到工具调用最大次数，禁止继续调用工具，结合上文所有信息给出最终回答"
        final_msg = [{"role": "system", "content": stop_tip + system_content}] + self.history_chat
        final_ans = await self.llm_client(final_msg, DEFAULT_TEMPERATURE)
        if final_ans is None:
            return "工具次数已经耗尽，且模型生成答案失败"
        self._append_chat("assistant", final_ans, persist=persist)
        return final_ans

    async def run(self, user_query: str, session_id: Optional[str] = None) -> str:
        """【整合入口】规划(Planning) → 执行 → 反思(Reflection) 完整链路

        支持按 session 持久化多轮记忆：
            - 未启用 memory 时行为与原版一致（纯内存、每次独立）
            - 启用 memory 时，自动从数据库加载最近窗口作为上下文。
              规划、反思等【内部中间过程】一律只进内存、不落库；
              本轮结束后仅把「用户的原始问题 + 最终回答」一次性写入数据库。
              这样每轮对话在库里只占 2 条记录，
              真实对话（如"我叫小明"）不会被反思/规划的调试消息挤出上下文窗口。
        """
        current_query = user_query
        if session_id:
            self.session_id = session_id
        if self.memory is not None:
            self.history_chat = self.memory.load_window(self.session_id)
            logger.info(f"已加载数据库历史窗口（session={self.session_id}，共{len(self.history_chat)}条）")
        else:
            self.history_chat.clear()  # 纯内存模式：每次独立问题，避免历史污染
        # ===== 1. Planning：复杂任务自动拆分为子任务（内部过程不落库） =====
        plan_info = await planning_step(current_query)
        if plan_info.get("need_plan") and plan_info.get("sub_task"):
            parts = []
            for i, task in enumerate(plan_info["sub_task"], start=1):
                sub_ans = await self._run_single(task, persist=False)
                parts.append(f"【子任务{i}：{task}】结果：{sub_ans}")
            final_ans = "\n".join(parts)
        else:
            final_ans = await self._run_single(current_query, persist=False)

        # ===== 2. Reflection：反思迭代修正（最多 max_reflect_round 轮，内部过程不落库）=====
        reflect_count = 0
        draft_ans = final_ans
        while reflect_count < MAX_REFLECT_ROUND:
            evidence = await asyncio.to_thread(self.seg.search, current_query, KB_TOP_K)
            evidence = "\n".join(item.get("content","") for item in evidence)
            check_info = await reflection_check(current_query, draft_ans,evidence)
            is_ok = check_info.get("is_correct", False)
            if is_ok:
                break
            fix_query = check_info.get("new_query") or current_query
            logger.info(f"【反思发现缺陷】{check_info.get('feedback', '')}，重新执行：{fix_query}")
            # 用修正查询重新检索（仅内存），但最终回答必须回到原始问题 user_query
            current_query = fix_query
            draft_ans = await self._run_single(current_query, persist=False,clean_history= True)
            reflect_count += 1

        # ===== 3. 持久化真实对话：仅 user 原始问题 + assistant 最终回答 =====
        # 规划/反思的内部消息一律不落库，避免污染多轮的记忆、挤出真实对话
        if self.memory is not None:
            self.memory.append_message(self.session_id, "user", user_query)
            self.memory.append_message(self.session_id, "assistant", draft_ans)
            logger.debug(f"本轮对话已持久化（session={self.session_id}）：user + assistant 共 2 条")
        return draft_ans
