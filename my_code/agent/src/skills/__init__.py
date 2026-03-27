"""
Skills 模块

实现 4 个核心技能：
1. communication_skill
2. schedule_skill
3. device_skill
4. info_skill

每个 skill 包含：
- parse: slot 解析
- clarify: 澄清生成
- execute: 工具执行
- recovery: 错误恢复
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass


@dataclass
class ParseResult:
    """解析结果"""
    slots: Dict[str, Any]
    missing_slots: List[str]
    confidence: float = 1.0


# ============================================================================
# Communication Skill
# ============================================================================

def communication_parse(query: str, memory: Any) -> ParseResult:
    """
    Communication skill slot 解析
    
    需要的 slots:
    - contact: 联系人
    - content: 消息内容（如果是发消息）
    - action: 'send_message' | 'make_call'
    """
    slots = {}
    missing_slots = []
    
    # 检测 action
    if any(kw in query for kw in ['发消息', '发短信']):
        slots['action'] = 'send_message'
    elif any(kw in query for kw in ['打电话', '呼叫']):
        slots['action'] = 'make_call'
    else:
        slots['action'] = 'send_message'  # 默认
    
    # 提取联系人（简化版）
    # TODO: 使用 NER 或 memory
    contact = extract_contact(query)
    if contact:
        slots['contact'] = contact
    else:
        # 尝试从 memory 获取
        if hasattr(memory, 'working_memory') and 'recent_contact' in memory.working_memory:
            slots['contact'] = memory.working_memory['recent_contact']
        else:
            missing_slots.append('contact')
    
    # 如果是发消息，需要 content
    if slots['action'] == 'send_message' and 'content' not in slots:
        content = extract_message_content(query)
        if content:
            slots['content'] = content
        else:
            missing_slots.append('content')
    
    return ParseResult(slots=slots, missing_slots=missing_slots)


def communication_clarify(missing_slots: List[str]) -> str:
    """生成澄清问题"""
    if 'contact' in missing_slots:
        return "请问您想联系谁？"
    if 'content' in missing_slots:
        return "请问您要发送什么内容？"
    return "请问您想做什么？"


def communication_execute(slots: Dict[str, Any]) -> Dict[str, Any]:
    """执行工具"""
    from src.tools.send_message import send_message
    from src.tools.make_call import make_call
    
    action = slots.get('action')
    contact = slots.get('contact')
    
    if action == 'send_message':
        content = slots.get('content', '')
        result = send_message(contact, content)
    elif action == 'make_call':
        result = make_call(contact)
    else:
        raise ValueError(f"Unknown action: {action}")
    
    return result


def communication_recovery(error_message: str) -> Dict[str, Any]:
    """错误恢复"""
    return {
        "retry": True,
        "updated_slots": {}
    }


# ============================================================================
# Schedule Skill
# ============================================================================

def schedule_parse(query: str, memory: Any) -> ParseResult:
    """
    Schedule skill slot 解析
    
    需要的 slots:
    - action: 'set_alarm' | 'create_reminder'
    - time: 时间
    - content: 提醒内容
    """
    slots = {}
    missing_slots = []
    
    # 检测 action
    if any(kw in query for kw in ['闹钟', '叫醒']):
        slots['action'] = 'set_alarm'
    elif any(kw in query for kw in ['提醒', '日程']):
        slots['action'] = 'create_reminder'
    else:
        slots['action'] = 'create_reminder'
    
    # 提取时间
    time_info = extract_time(query)
    if time_info:
        slots['time'] = time_info
    else:
        missing_slots.append('time')
    
    # 提取内容
    content = extract_reminder_content(query)
    if content:
        slots['content'] = content
    else:
        missing_slots.append('content')
    
    return ParseResult(slots=slots, missing_slots=missing_slots)


def schedule_clarify(missing_slots: List[str]) -> str:
    """生成澄清问题"""
    if 'time' in missing_slots:
        return "请问您想设置什么时间？"
    if 'content' in missing_slots:
        return "请问提醒您做什么？"
    return "请问您想设置什么日程？"


def schedule_execute(slots: Dict[str, Any]) -> Dict[str, Any]:
    """执行工具"""
    from src.tools.set_alarm import set_alarm
    from src.tools.create_reminder import create_reminder
    
    action = slots.get('action')
    
    if action == 'set_alarm':
        time = slots.get('time')
        result = set_alarm(time)
    elif action == 'create_reminder':
        time = slots.get('time')
        content = slots.get('content', '')
        result = create_reminder(time, content)
    else:
        raise ValueError(f"Unknown action: {action}")
    
    return result


def schedule_recovery(error_message: str) -> Dict[str, Any]:
    """错误恢复"""
    return {
        "retry": True,
        "updated_slots": {}
    }


# ============================================================================
# Device Skill
# ============================================================================

def device_parse(query: str, memory: Any) -> ParseResult:
    """
    Device skill slot 解析
    
    需要的 slots:
    - action: 'open_app' | 'close_app'
    - app_name: 应用名称
    """
    slots = {}
    missing_slots = []
    
    # 检测 action
    if any(kw in query for kw in ['打开', '开启']):
        slots['action'] = 'open_app'
    elif any(kw in query for kw in ['关闭', '关掉']):
        slots['action'] = 'close_app'
    else:
        slots['action'] = 'open_app'
    
    # 提取应用名称
    app_name = extract_app_name(query)
    if app_name:
        slots['app_name'] = app_name
    else:
        missing_slots.append('app_name')
    
    return ParseResult(slots=slots, missing_slots=missing_slots)


def device_clarify(missing_slots: List[str]) -> str:
    """生成澄清问题"""
    if 'app_name' in missing_slots:
        return "请问您想打开哪个应用？"
    return "请问您想操作哪个应用？"


def device_execute(slots: Dict[str, Any]) -> Dict[str, Any]:
    """执行工具"""
    from src.tools.open_app import open_app
    
    app_name = slots.get('app_name')
    result = open_app(app_name)
    return result


def device_recovery(error_message: str) -> Dict[str, Any]:
    """错误恢复"""
    return {
        "retry": True,
        "updated_slots": {}
    }


# ============================================================================
# Info Skill
# ============================================================================

def info_parse(query: str, memory: Any) -> ParseResult:
    """
    Info skill slot 解析
    
    需要的 slots:
    - query_type: 'weather' | 'general'
    - city: 城市（如果是天气）
    - question: 问题内容
    """
    slots = {}
    missing_slots = []
    
    # 检测 query 类型
    if '天气' in query:
        slots['query_type'] = 'weather'
        # 提取城市
        city = extract_city(query)
        if city:
            slots['city'] = city
        else:
            # 从 memory 获取
            if hasattr(memory, 'working_memory') and 'recent_city' in memory.working_memory:
                slots['city'] = memory.working_memory['recent_city']
            else:
                missing_slots.append('city')
    else:
        slots['query_type'] = 'general'
    
    slots['question'] = query
    
    return ParseResult(slots=slots, missing_slots=missing_slots)


def info_clarify(missing_slots: List[str]) -> str:
    """生成澄清问题"""
    if 'city' in missing_slots:
        return "请问您想查询哪个城市的天气？"
    return "请问您想查询什么信息？"


def info_execute(slots: Dict[str, Any]) -> Dict[str, Any]:
    """执行工具"""
    from src.tools.get_weather import get_weather
    
    query_type = slots.get('query_type')
    
    if query_type == 'weather':
        city = slots.get('city')
        result = get_weather(city)
    else:
        # 通用查询（未来接 RAG）
        result = {"answer": slots.get('question', '')}
    
    return result


def info_recovery(error_message: str) -> Dict[str, Any]:
    """错误恢复"""
    return {
        "retry": True,
        "updated_slots": {}
    }


# ============================================================================
# Helper Functions
# ============================================================================

def extract_contact(query: str) -> Optional[str]:
    """提取联系人（简化版）"""
    # TODO: 使用 NER 或 memory
    patterns = [r'给 (\w+) 发', r'联系 (\w+)', r'呼叫 (\w+)']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def extract_message_content(query: str) -> Optional[str]:
    """提取消息内容"""
    patterns = [r'说 (.+)', r'发送 (.+)']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def extract_time(query: str) -> Optional[str]:
    """提取时间"""
    # TODO: 使用时间解析库
    patterns = [r'(\d+ [点時])', r'(明天|后天|早上|晚上)']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def extract_reminder_content(query: str) -> Optional[str]:
    """提取提醒内容"""
    patterns = [r'提醒我 (.+)', r'记得 (.+)']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def extract_app_name(query: str) -> Optional[str]:
    """提取应用名称"""
    patterns = [r'打开 (\w+)', r'开启 (\w+)']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def extract_city(query: str) -> Optional[str]:
    """提取城市"""
    patterns = [r'(\w+) 天气', r'(\w+) 市']
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


# ============================================================================
# Skill Registry
# ============================================================================

# Skill 注册表
SKILLS = {
    'communication': {
        'parse': communication_parse,
        'clarify': communication_clarify,
        'execute': communication_execute,
        'recovery': communication_recovery
    },
    'schedule': {
        'parse': schedule_parse,
        'clarify': schedule_clarify,
        'execute': schedule_execute,
        'recovery': schedule_recovery
    },
    'device': {
        'parse': device_parse,
        'clarify': device_clarify,
        'execute': device_execute,
        'recovery': device_recovery
    },
    'info': {
        'parse': info_parse,
        'clarify': info_clarify,
        'execute': info_execute,
        'recovery': info_recovery
    }
}


def get_skill_parser(skill_name: str) -> Optional[Callable]:
    """获取 skill 的 parse 函数"""
    skill = SKILLS.get(skill_name)
    return skill['parse'] if skill else None


def get_skill_clarifier(skill_name: str) -> Optional[Callable]:
    """获取 skill 的 clarify 函数"""
    skill = SKILLS.get(skill_name)
    return skill['clarify'] if skill else None


def get_skill_executor(skill_name: str) -> Optional[Callable]:
    """获取 skill 的 execute 函数"""
    skill = SKILLS.get(skill_name)
    return skill['execute'] if skill else None


def get_skill_recovery(skill_name: str) -> Optional[Callable]:
    """获取 skill 的 recovery 函数"""
    skill = SKILLS.get(skill_name)
    return skill['recovery'] if skill else None
