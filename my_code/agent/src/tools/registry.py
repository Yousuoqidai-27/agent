import yaml
from typing import Dict, Any, Callable
from pathlib import Path


class ToolRegistry:
    """工具注册表"""
    
    def __init__(self, config_path: str = None):
        self.tools: Dict[str, Callable] = {}
        self.schemas: Dict[str, Dict[str, Any]] = {}
        
        if config_path is None:
            # 从 src/tools 向上到 agent，再进入 configs
            config_path = Path(__file__).parent.parent / "configs" / "tools.yaml"
        
        self.load_schemas(config_path)
    
    def load_schemas(self, config_path: str):
        """加载工具 schema 配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        for tool_name, schema in config.get('tools', {}).items():
            self.schemas[tool_name] = schema
    
    def register(self, name: str, func: Callable):
        """注册工具函数"""
        self.tools[name] = func
    
    def get_schema(self, name: str) -> Dict[str, Any]:
        """获取工具 schema"""
        return self.schemas.get(name, {})
    
    def get_tool(self, name: str) -> Callable:
        """获取工具函数"""
        return self.tools.get(name)
    
    def list_tools(self) -> list:
        """列出所有已注册工具"""
        return list(self.tools.keys())
    
    def get_required_slots(self, tool_name: str) -> list:
        """获取工具的必需槽位"""
        schema = self.get_schema(tool_name)
        return schema.get('required_slots', [])
    
    def get_optional_slots(self, tool_name: str) -> list:
        """获取工具的可选槽位"""
        schema = self.get_schema(tool_name)
        return schema.get('optional_slots', [])


# 全局注册表实例
registry = ToolRegistry()
