"""课表查询业务工具"""
from campus_agent.schemas.schemass import CourseQuery
from campus_agent.utils.logger_config import logger

MOCK_COURSE_DATABASE = {
    "高一（三）班": "早上:数学，数学，语文，英语，下午:政治，英语，数学，晚上:自习",
    "高一（六）班": "早上:数学，体育，语文，英语，下午:政治，数学，数学，晚上:考试"
}


def query_class_course_schedule(place: str) -> str:
    """根据班级/教室查询课表"""
    try:
        valid_param = CourseQuery(place=place)
    except Exception as e:
        logger.error(f"课表查询参数校验失败：{e}")
        return f"参数校验失败：{str(e)}"

    target_place = valid_param.place
    course_info = MOCK_COURSE_DATABASE.get(target_place, "暂无该班级/教室课表数据")
    return f"{target_place}：{course_info}"