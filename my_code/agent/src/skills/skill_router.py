"""
Skill Router

将 query 分发到具体的 skill
"""

from typing import Dict, Any
import re


def route_to_skill(query: str) -> str:
    """
    根据 query 路由到具体 skill
    
    Args:
        query: 用户输入
    
    Returns:
        skill_name: 'communication' | 'schedule' | 'device' | 'info'
    """
    query_lower = query.lower()
    
    # Communication skill: 发消息、打电话
    if any(keyword in query_lower for keyword in ['发消息', '打电话', '呼叫', '联系']):
        return 'communication'
    
    # Schedule skill: 闹钟、提醒、日程
    if any(keyword in query_lower for keyword in ['闹钟', '提醒', '日程', '会议', '预约']):
        return 'schedule'
    
    # Device skill: 打开应用、设备控制
    if any(keyword in query_lower for keyword in ['打开', '关闭', '应用', 'app']):
        return 'device'
    
    # Info skill: 天气、查询信息
    if any(keyword in query_lower for keyword in ['天气', '查询', '是什么', '在哪里', '怎么']):
        return 'info'
    
    # 默认 info skill
    return 'info'


# Skill 关键词映射
SKILL_KEYWORDS = {
    'communication': ['消息', '电话', '联系', '短信', '微信'],
    'schedule': ['闹钟', '提醒', '日程', '会议', '预约', '时间'],
    'device': ['打开', '关闭', '应用', 'app', '程序'],
    'info': ['天气', '查询', '信息', '知识', '是什么']
}
