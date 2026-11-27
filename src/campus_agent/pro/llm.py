"""Explicit provider adapters; no credentials or network requests at import time."""
import asyncio
import json
import os
import httpx

class LLM:
    def __init__(self):
        self.provider = os.getenv('LLM_PROVIDER', 'deepseek')
        self.key = os.getenv('LLM_API_KEY', '')
        self.model = os.getenv('LLM_MODEL', 'deepseek-chat')
        self.base = os.getenv('LLM_BASE_URL', 'https://api.deepseek.com').rstrip('/')

    async def complete(self, system, user):
        if not self.key:
            raise RuntimeError('Configure LLM_API_KEY in local .env')
        headers = {'Authorization': f'Bearer {self.key}'}
        body = {'model': self.model, 'max_tokens': 1800, 'temperature': 0,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        path = '/chat/completions'
        if self.provider == 'claude':
            headers = {'x-api-key': self.key, 'anthropic-version': '2023-06-01'}
            body['system'] = system
            body['messages'] = [{'role': 'user', 'content': user}]
            path = '/messages'
        async with httpx.AsyncClient(timeout=45) as client:
            for attempt in range(3):
                try:
                    response = await client.post(self.base + path, headers=headers, json=body)
                    response.raise_for_status()
                    data = response.json()
                    if self.provider == 'claude':
                        return ''.join(x.get('text', '') for x in data['content'])
                    return data['choices'][0]['message']['content']
                except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (429, 500, 502, 503, 504):
                        raise
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2 ** attempt)

    async def json(self, system, user):
        raw = (await self.complete(system + '\nReturn only a JSON object.', user)).strip()
        if raw.startswith('```'):
            raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError('Expected JSON object')
        return result
