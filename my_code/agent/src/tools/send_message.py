from typing import Dict, Any


def send_message(contact: str, content: str, channel: str = "default") -> Dict[str, Any]:
    """
    发送消息给联系人（mock 实现）
    
    模拟场景：
    - 联系人"张三"、"李四"、"王五"存在
    - 联系人为空或不存在时失败
    - 内容为空时失败
    """
    # 模拟联系人数据库
    known_contacts = ["张三", "李四", "王五", "小明", "小红"]
    
    # 检查联系人
    if not contact:
        return {
            "success": False,
            "result": None,
            "error_type": "contact_not_found",
            "meta": {"message": "联系人不能为空"}
        }
    
    if contact not in known_contacts:
        return {
            "success": False,
            "result": None,
            "error_type": "contact_not_found",
            "meta": {"message": f"未找到联系人：{contact}"}
        }
    
    # 检查内容
    if not content or content.strip() == "":
        return {
            "success": False,
            "result": None,
            "error_type": "empty_content",
            "meta": {"message": "消息内容不能为空"}
        }
    
    # 模拟成功发送
    return {
        "success": True,
        "result": {
            "message_id": "msg_12345",
            "contact": contact,
            "content": content,
            "channel": channel
        },
        "error_type": None,
        "meta": {"message": f"消息已发送给{contact}"}
    }
