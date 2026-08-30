"""成绩平均分计算工具"""
from campus_agent.schemas.schemass import ScoreInput


def calculate_score_average(scores: str) -> str:
    """输入逗号分隔分数字符串，计算平均分"""
    validated = ScoreInput(scores=scores)
    score_list = validated.valid_data
    average = sum(score_list) / len(score_list)
    if average.is_integer():
        average = int(average)
    return f"输入分数：{validated.scores}，平均分：{average}"