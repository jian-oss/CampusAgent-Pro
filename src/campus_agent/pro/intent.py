import asyncio
import math
import re
from dataclasses import dataclass

PATTERNS = {
    'emergency': ['火灾', '受伤', '急救', '危险'],
    'human': ['转人工', '人工客服'],
    'complaint': ['投诉', '举报', '不满意'],
    'study': ['学习', '图书馆', '课程', '考试', '奖学金'],
    'dining': ['食堂', '餐饮', '吃饭', '饭菜', '过敏'],
    'travel': ['出行', '校车', '公交', '地铁', '怎么去'],
    'general': ['你好', '校园', '访客'],
}
EXAMPLES = {
    'emergency': '实验室发生火灾有人受伤需要急救', 'human': '我要转人工客服协助处理',
    'complaint': '我要投诉服务态度并举报问题', 'study': '访客如何进入图书馆学习查询课程',
    'dining': '食堂在哪里吃饭餐饮营业时间', 'travel': '从食堂怎么去地铁站乘校车',
    'general': '你好介绍一下校园访客服务',
}

@dataclass
class Intent:
    label: str
    confidence: float
    entities: dict
    domains: list
    scores: dict
    channels: list

class IntentRecognizer:
    def __init__(self, llm, vectors):
        self.llm, self.vectors = llm, vectors

    async def recognize(self, message):
        pattern = {k: sum(w in message for w in words) for k, words in PATTERNS.items()}
        async def semantic():
            return await self.llm.json(
                'Classify campus intent. Labels: ' + ','.join(PATTERNS) +
                '. Return {"scores": {label: probability}, "entities": {}}. '
                'Examples: 食堂几点开门 -> dining; 校车在哪 -> travel; 我要投诉 -> complaint; 转人工 -> human.', message)
        results = await asyncio.gather(semantic(), self.vectors.similarities(message, list(EXAMPLES.values())), return_exceptions=True)
        votes = [(pattern, .30, 'pattern')]
        entities = {}
        if not isinstance(results[0], Exception):
            data = results[0]
            scores = data.get('scores', {})
            if isinstance(scores, dict):
                votes.append(({k: max(0, min(1, float(scores.get(k, 0)))) for k in PATTERNS}, .45, 'llm'))
            if isinstance(data.get('entities'), dict):
                entities = data['entities']
        if not isinstance(results[1], Exception):
            votes.append((dict(zip(PATTERNS, results[1])), .25, 'embedding'))
        # Only available, nonempty channels contribute; redistribute weights per request.
        votes = [(s, w, n) for s, w, n in votes if sum(s.values()) > 0]
        total_weight = sum(w for _, w, _ in votes) or 1
        fused = {k: 0.0 for k in PATTERNS}
        for scores, weight, _ in votes:
            denom = sum(scores.values()) or 1
            for k in fused:
                fused[k] += weight / total_weight * scores.get(k, 0) / denom
        label = max(fused, key=fused.get) if votes else 'general'
        # Explicit escalation requests are safety/business rules and override voting.
        for priority in ('emergency', 'human', 'complaint'):
            if pattern[priority]:
                label = priority
                break
        domains = [k for k in ('study', 'dining', 'travel') if pattern[k]]
        if label in ('study', 'dining', 'travel') and label not in domains:
            domains.insert(0, label)
        entities.setdefault('times', re.findall(r'\d{1,2}:\d{2}', message))
        return Intent(label, round(fused[label], 4), entities, domains, fused, [n for _, _, n in votes])
