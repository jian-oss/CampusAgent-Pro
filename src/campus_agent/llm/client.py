"""
DeepSeek LLM HTTP请求客户端，内置重试、异常捕获、统一请求封装
"""
import asyncio
import random
import logging
from typing import List, Dict, Optional
import httpx
from campus_agent.settings import (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_ID, LLM_TIMEOUT)

logger = logging.getLogger(__name__)

async def chat_completion(
    messages: List[Dict[str, str]],
    temperature: float
   ) -> Optional[str]:
    """发起对话请求，带失败重试机制"""
    payload = {
        "model":LLM_MODEL_ID,
        "messages": messages,
        "temperature": temperature
    }
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    max_retry_times = 2
    for attempt in range(max_retry_times+1):
        data = None
        try:
            async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
                resp = await client.post(
                    url = LLM_BASE_URL,
                    json=payload,
                    headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException:
            if attempt < max_retry_times:
                logger.error(f"连接超时，这是第{attempt+1}次尝试")
                continue
            return "【LLM调用失败】请求大模型超时，请减少问题长度或稍后重试"
        except httpx.HTTPStatusError as http_err:
            status_code = http_err.response.status_code
            if status_code in (400,401,402,403):
                return f"【LLM调用失败】HTTP{status_code}:{http_err.response.text[:200]}——请检查API Key、配额或请求格式"
            if status_code == 429:
                if attempt >= max_retry_times:
                    return f"【LLM调用】限流，已经重试{max_retry_times}次，请稍后再试"
                retry_after = http_err.response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait_time = int(retry_after)
                else:
                    wait_time = 2**attempt
                    wait_time += random.uniform(0, 1)
                logger.error(f"触发限流429，等待{wait_time:.2f}秒后重试（第{attempt+1}次）")
                await asyncio.sleep(wait_time)
                continue
            if status_code >= 500:
                if attempt >= max_retry_times:
                    return f"【LLM调用失败】服务器错误HTTP{status_code},已经重试{max_retry_times}"
                wait_time = (2**attempt)*random.uniform(0, 1)
                logger.warning(f"服务端5xx错误{status_code}, 等待{wait_time:.2f}s重试，第{attempt}次")
                await asyncio.sleep(wait_time)
                continue
            return f"【LLM调用失败】HTTP{status_code}:{http_err.response.text[:200]}"
        except Exception as e:
            logger.error(f"出现其他异常{e}")
        if not isinstance(data, dict):
            return "【LLM调用失败】接口返回格式异常"
        if "error" in data:
            return f"【LLM调用失败】{data['error'].get('message', '大模型接口返回未知错误')}"
        choices = data.get("choices", [])
        if not choices:
            return "【大模型LLM调用失败】未返回有效内容"
        return choices[0]["message"]["content"]
    return "【LLM调用失败】重试次数已用完"
"""
if __name__ == "__main__":
    result = asyncio.run(chat_completion([{"role": "user", "content": "你好"}],0.1))
    print("回答:", result)
"""







