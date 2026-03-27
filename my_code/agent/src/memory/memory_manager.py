"""
Memory Manager

管理 working memory 和 preference memory
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class MemoryManager:
    """记忆管理器"""
    
    def __init__(self, memory_dir: str = "data/memory"):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        
        self.working_memory_file = self.memory_dir / "working_memory.json"
        self.preferences_file = self.memory_dir / "preferences.json"
        
        # 加载记忆
        self.working_memory = self._load_memory(self.working_memory_file)
        self.preferences = self._load_memory(self.preferences_file)
    
    def _load_memory(self, file_path: Path) -> Dict[str, Any]:
        """加载记忆文件"""
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_memory(self, file_path: Path, data: Dict[str, Any]):
        """保存记忆文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_working_memory(self) -> Dict[str, Any]:
        """获取 working memory"""
        return self.working_memory
    
    def update_working_memory(self, key: str, value: Any):
        """更新 working memory"""
        self.working_memory[key] = value
        self._save_memory(self.working_memory_file, self.working_memory)
    
    def get_preference(self, key: str, default: Any = None) -> Any:
        """获取 preference"""
        return self.preferences.get(key, default)
    
    def update_preference(self, key: str, value: Any):
        """更新 preference"""
        self.preferences[key] = value
        self._save_memory(self.preferences_file, self.preferences)
    
    def get_recent_contact(self) -> Optional[str]:
        """获取最近联系人"""
        return self.working_memory.get('recent_contact')
    
    def get_recent_city(self) -> Optional[str]:
        """获取最近城市"""
        return self.working_memory.get('recent_city')
    
    def get_favorite_app(self) -> Optional[str]:
        """获取常用应用"""
        return self.preferences.get('favorite_app')
    
    def get_contact_alias(self, name: str) -> Optional[str]:
        """获取联系人别名"""
        aliases = self.preferences.get('contact_aliases', {})
        return aliases.get(name)
    
    def clear_working_memory(self):
        """清空 working memory"""
        self.working_memory = {}
        self._save_memory(self.working_memory_file, self.working_memory)


# 全局实例
_memory_manager: Optional[MemoryManager] = None


def get_memory_manager() -> MemoryManager:
    """获取记忆管理器实例"""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager
