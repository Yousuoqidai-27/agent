# -*- coding: utf-8 -*-
from typing import Dict, Any


def get_weather(city: str, date: str = "today") -> Dict[str, Any]:
    """
    查询天气（mock 实现）
    
    模拟场景：
    - 支持城市：北京、上海、广州、深圳、杭州
    - 其他城市会失败
    """
    # 模拟支持的城市
    supported_cities = ["北京", "上海", "广州", "深圳", "杭州"]
    
    # 检查城市
    if not city:
        return {
            "success": False,
            "result": None,
            "error_type": "city_not_found",
            "meta": {"message": "城市名称不能为空"}
        }
    
    if city not in supported_cities:
        return {
            "success": False,
            "result": None,
            "error_type": "city_not_found",
            "meta": {
                "message": f"暂不支持查询{city}的天气",
                "suggestions": supported_cities
            }
        }
    
    # 模拟天气数据
    weather_data = {
        "北京": {"temp": "15°C", "condition": "晴", "aqi": 50},
        "上海": {"temp": "18°C", "condition": "多云", "aqi": 65},
        "广州": {"temp": "25°C", "condition": "阴", "aqi": 45},
        "深圳": {"temp": "26°C", "condition": "小雨", "aqi": 40},
        "杭州": {"temp": "17°C", "condition": "晴", "aqi": 55}
    }
    
    weather = weather_data.get(city, {})
    
    # 模拟成功查询
    return {
        "success": True,
        "result": {
            "city": city,
            "date": date,
            "temperature": weather.get("temp", "未知"),
            "condition": weather.get("condition", "未知"),
            "aqi": weather.get("aqi", "未知")
        },
        "error_type": None,
        "meta": {"message": f"{city}今天{weather.get('condition', '未知')}，气温{weather.get('temp', '未知')}"}
    }
