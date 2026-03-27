from typing import Dict, Any


def set_alarm(time: str, label: str = "", repeat: str = "once") -> Dict[str, Any]:
    """
    设置闹钟（mock 实现）
    
    模拟场景：
    - 时间必须包含数字
    - 不包含数字的时间格式失败
    """
    # 简单验证时间格式
    if not time or not any(char.isdigit() for char in time):
        return {
            "success": False,
            "result": None,
            "error_type": "invalid_time",
            "meta": {"message": "时间格式无效，请提供具体时间（如：明天早上 7 点）"}
        }
    
    # 模拟成功设置闹钟
    return {
        "success": True,
        "result": {
            "alarm_id": "alarm_11111",
            "time": time,
            "label": label,
            "repeat": repeat
        },
        "error_type": None,
        "meta": {"message": f"闹钟已设置在{time}"}
    }
