import asyncio
import json
import time
import uuid

class Memory:
    def __init__(self, redis, store, llm):
        self.redis, self.store, self.llm = redis, store, llm

    @staticmethod
    def key(user, session):
        import hashlib
        return 'campus:work:' + hashlib.sha256(json.dumps([user, session]).encode()).hexdigest()

    async def load(self, user, session, query):
        history = await self.redis.lrange(self.key(user, session), -12, -1)
        def read():
            episodes = self.store.episodes
            found = episodes.get(where={'user': user}, limit=1)
            memories = []
            if found['ids']:
                memories = episodes.query(query_texts=[query], where={'user': user}, n_results=3)['documents'][0]
            profile = self.store.profiles.get(ids=[user])['documents']
            return {'episodes': memories, 'profile': profile}
        long_term = await asyncio.to_thread(read)
        return {'working': [json.loads(x) for x in history], **long_term}

    async def save(self, user, session, question, answer):
        key = self.key(user, session)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, json.dumps({'question': question, 'answer': answer}, ensure_ascii=False))
            pipe.ltrim(key, -12, -1)
            pipe.expire(key, 86400)
            await pipe.execute()
        summary = await self.llm.json(
            'Summarize conversation as {"summary": string, "explicit_preferences": string}. '
            'Only include explicitly stated campus preferences, no inferred personal traits. Empty string if none.',
            json.dumps({'question': question, 'answer': answer}, ensure_ascii=False))
        def persist():
            self.store.episodes.upsert(ids=[str(uuid.uuid4())], documents=[str(summary.get('summary') or question)], metadatas=[{'user': user, 'session': session, 'time': time.time()}])
            preference = summary.get('explicit_preferences')
            if preference:
                self.store.profiles.upsert(ids=[user], documents=[str(preference)], metadatas=[{'user': user}])
        await asyncio.to_thread(persist)
