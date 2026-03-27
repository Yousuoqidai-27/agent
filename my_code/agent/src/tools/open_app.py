from typing import Dict, Any


def open_app(app_name: str) -> Dict[str, Any]:
    """
    打开应用程序（mock 实现）
    
    模拟场景：
    - 常见应用存在：微信、支付宝、电话、短信、相机、日历、地图、音乐
    - "飞书"等未安装应用会失败
    """
    # 模拟已安装应用列表
    installed_apps = ["微信", "支付宝", "电话", "短信", "相机", "日历", "地图", "音乐", "浏览器", "邮箱"]
    
    # 检查应用
    if not app_name:
        return {
            "success": False,
            "result": None,
            "error_type": "app_not_found",
            "meta": {"message": "应用名称不能为空"}
        }
    
    if app_name not in installed_apps:
        return {
            "success": False,
            "result": None,
            "error_type": "app_not_found",
            "meta": {
                "message": f"未安装应用：{app_name}",
                "suggestions": installed_apps[:3]
            }
        }
    
    # 模拟成功打开应用
    return {
        "success": True,
        "result": {
            "app_id": f"app_{app_name}",
            "app_name": app_name,
            "status": "opened"
        },
        "error_type": None,
        "meta": {"message": f"已打开{app_name}"}
    }
