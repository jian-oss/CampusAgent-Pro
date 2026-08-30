# src/campus_agent/schemas.py
from pydantic import BaseModel, Field, field_validator, model_validator


class CourseQuery(BaseModel):
    """课表查询工具入参校验模型"""
    place: str

    @field_validator("place")
    @classmethod
    def check_place(cls, v: str):
        v = v.strip()
        if not v:
            raise ValueError("place不能为空")
        return v


class ScoreInput(BaseModel):
    """平均分计算工具成绩输入校验模型"""
    scores: str
    valid_data: list[float] = Field(default_factory=list)

    @field_validator("scores")
    @classmethod
    def check_scores_input(cls, v: str):
        v = v.strip()
        if not v:
            raise ValueError("分数输入不能为空")
        return v

    @model_validator(mode="after")
    def parse_valid_scores(self):
        items = [s.strip() for s in self.scores.split(",") if s.strip()]
        nums = []
        for item in items:
            try:
                val = float(item)
            except ValueError:
                raise ValueError(f"「{item}」不是合法数字")
            if not 0 <= val <= 100:
                raise ValueError(f"分数 {val} 超出0~100合法区间")
            nums.append(val)
        if not nums:
            raise ValueError("未解析到有效分数")
        self.valid_data = nums
        return self