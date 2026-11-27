import asyncio
from pathlib import Path
from unittest.mock import AsyncMock
import pytest
from campus_agent.pro.intent import IntentRecognizer
from campus_agent.pro.retrieval import Retriever
from campus_agent.pro.skills import Skills
from campus_agent.pro.orchestrator import Orchestrator
from campus_agent.pro.memory import Memory
from evals.run import retrieval_metrics

@pytest.mark.asyncio
async def test_fusion_and_emergency_override():
    llm = AsyncMock()
    llm.json.return_value = {'scores': {'study': 1}, 'entities': {'place': '食堂'}}
    store = AsyncMock()
    store.similarities.return_value = [0, 0, 0, 1, 0, 0, 0]
    result = await IntentRecognizer(llm, store).recognize('食堂火灾怎么坐校车离开')
    assert result.label == 'emergency'
    assert result.domains == ['dining', 'travel']
    assert len(result.channels) == 3

@pytest.mark.asyncio
async def test_missing_channels_reweights_pattern():
    llm, store = AsyncMock(), AsyncMock()
    llm.json.side_effect = RuntimeError('offline')
    store.similarities.side_effect = RuntimeError('offline')
    result = await IntentRecognizer(llm, store).recognize('图书馆')
    assert result.label == 'study' and result.confidence == 1

@pytest.mark.asyncio
async def test_query_expansion_dedup_and_rerank():
    llm, store = AsyncMock(), AsyncMock()
    llm.json.side_effect = [{'queries': ['opening', 'route']}, {'ids': ['b', 'a']}]
    store.search.side_effect = [
        [{'id': 'a', 'text': 'library'}],
        [{'id': 'duplicate', 'text': 'library'}],
        [{'id': 'b', 'text': 'bus'}]]
    docs = await Retriever(llm, store).retrieve('question')
    assert [d['id'] for d in docs] == ['b', 'a']
    assert store.search.await_count == 3

def test_skill_scopes_and_keywords():
    skills = Skills(Path(__file__).parents[2] / 'skills')
    assert len(skills.select('dining', '饭菜过敏')) == 2
    assert len(skills.select('study', '过敏')) == 1
    assert Memory.key('a:b', 'c') != Memory.key('a', 'b:c')

def test_metrics():
    assert retrieval_metrics(['x', 'b', 'b'], ['b', 'c']) == {'recall@5': .5, 'mrr@5': .5, 'hit@5': 1}

@pytest.mark.asyncio
async def test_parallel_agents_and_skills():
    llm, store, memory = AsyncMock(), AsyncMock(), AsyncMock()
    llm.json.return_value = {'scores': {'travel': 1}}
    store.similarities.return_value = [0, 0, 0, 0, .4, .8, 0]
    memory.load.return_value = {}
    llm.complete.return_value = 'demo response'
    store.search.return_value = []
    orchestrator = Orchestrator(llm, store, memory, Skills(Path(__file__).parents[2] / 'skills'))
    response = await orchestrator.run('食堂吃饭后坐校车', 'user', 'session')
    assert {a['agent'] for a in response['agents']} == {'dining', 'travel'}
    assert response['agents'][0]['role'] == 'primary'
    memory.save.assert_awaited_once()

@pytest.mark.asyncio
async def test_escalation_never_claims_real_dispatch():
    llm, store, memory = AsyncMock(), AsyncMock(), AsyncMock()
    llm.json.return_value = {'scores': {'general': 1}}
    store.similarities.return_value = [0] * 7
    orchestrator = Orchestrator(llm, store, memory, Skills('skills'))
    result = await orchestrator.run('我要转人工', 'u', 's')
    assert result['escalation'] == 'human'
    memory.load.assert_not_awaited()
