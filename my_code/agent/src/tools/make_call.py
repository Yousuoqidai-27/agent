from typing import Dict, Any


def make_call(contact: str) -> Dict[str, Any]:
    """
    给联系人打电话（mock 实现）
    
    模拟场景：
    - 联系人"张三"、"李四"、"王五"存在
    - 联系人为空或不存在时失败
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
    
    # 模拟成功拨打电话
    return {
        "success": True,
        "result": {
            "call_id": "call_67890",
            "contact": contact,
            "status": "calling"
        },
        "error_type": None,
        "meta": {"message": f"正在拨打{contact}的电话"}
    }
