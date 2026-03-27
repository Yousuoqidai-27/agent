from typing import Dict, Any


def create_reminder(time: str, content: str) -> Dict[str, Any]:
    """
    创建提醒事项（mock 实现）
    
    模拟场景：
    - 时间必须包含数字
    - 内容不能为空
    """
    # 验证时间格式
    if not time or not any(char.isdigit() for char in time):
        return {
            "success": False,
            "result": None,
            "error_type": "invalid_time",
            "meta": {"message": "时间格式无效，请提供具体时间"}
        }
    
    # 验证内容
    if not content or content.strip() == "":
        return {
            "success": False,
            "result": None,
            "error_type": "empty_content",
            "meta": {"message": "提醒内容不能为空"}
        }
    
    # 模拟成功创建提醒
    return {
        "success": True,
        "result": {
            "reminder_id": "reminder_22222",
            "time": time,
            "content": content
        },
        "error_type": None,
        "meta": {"message": f"已在{time}创建提醒：{content}"}
    }
