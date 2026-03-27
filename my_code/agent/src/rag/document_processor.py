"""
文档处理器
负责文档加载、分块、预处理
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass


@dataclass
class Chunk:
    """文档块"""
    content: str
    metadata: Dict[str, Any]
    chunk_index: int = 0
    char_start: int = 0
    char_end: int = 0


class DocumentProcessor:
    """文档处理器"""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None
    ):
        """
        初始化文档处理器
        
        Args:
            chunk_size: 块大小（字符数）
            chunk_overlap: 块重叠大小
            separators: 分隔符列表
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # 默认分隔符（按优先级排序）
        self.separators = separators or [
            "\n\n",  # 段落分隔
            "\n",    # 换行
            "。",    # 中文句号
            "！",    # 中文感叹号
            "？",    # 中文问号
            ". ",    # 英文句号+空格
            "! ",    # 英文感叹号
            "? ",    # 英文问号
            "；",    # 中文分号
            "; ",    # 英文分号
            ", ",    # 英文逗号
            "，",    # 中文逗号
            " "      # 空格（最后手段）
        ]
    
    def load_text_file(self, file_path: str) -> str:
        """加载文本文件"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def load_txt_as_documents(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        加载文本文件并分割为文档
        
        Args:
            file_path: 文件路径
            metadata: 元数据
            
        Returns:
            文档列表
        """
        text = self.load_text_file(file_path)
        chunks = self.chunk_text(text)
        
        file_metadata = metadata or {}
        file_metadata["source"] = str(file_path)
        file_metadata["file_name"] = Path(file_path).name
        
        documents = []
        for i, chunk in enumerate(chunks):
            doc = {
                "content": chunk.content,
                "metadata": {
                    **file_metadata,
                    "chunk_index": i,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end
                }
            }
            documents.append(doc)
        
        return documents
    
    def chunk_text(self, text: str) -> List[Chunk]:
        """
        文本分块
        
        Args:
            text: 原始文本
            
        Returns:
            块列表
        """
        if not text or not text.strip():
            return []
        
        chunks = []
        chunk_index = 0
        
        # 首先尝试按段落分割
        paragraphs = self._split_by_paragraphs(text)
        
        current_chunk = ""
        current_start = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # 如果单个段落就超过chunk_size，需要进一步分割
            if len(para) > self.chunk_size:
                # 先保存当前chunk
                if current_chunk:
                    chunks.append(Chunk(
                        content=current_chunk.strip(),
                        metadata={},
                        chunk_index=chunk_index,
                        char_start=current_start,
                        char_end=current_start + len(current_chunk)
                    ))
                    chunk_index += 1
                    current_chunk = ""
                
                # 分割长段落
                long_chunks = self._split_long_text(para)
                for lc in long_chunks:
                    chunks.append(Chunk(
                        content=lc["content"],
                        metadata={},
                        chunk_index=chunk_index,
                        char_start=lc["start"],
                        char_end=lc["end"]
                    ))
                    chunk_index += 1
                continue
            
            # 检查添加当前段落是否会超过chunk_size
            if len(current_chunk) + len(para) + 1 <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n" + para
                else:
                    current_chunk = para
                    current_start = text.find(para, current_start)
            else:
                # 保存当前chunk，开始新的
                if current_chunk:
                    chunks.append(Chunk(
                        content=current_chunk.strip(),
                        metadata={},
                        chunk_index=chunk_index,
                        char_start=current_start,
                        char_end=current_start + len(current_chunk)
                    ))
                    chunk_index += 1
                
                # 开始新chunk，保留overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + "\n" + para
                    current_start = current_start + len(current_chunk) - len(overlap_text) - 1
                else:
                    current_chunk = para
                    current_start = text.find(para, current_start)
        
        # 保存最后一个chunk
        if current_chunk:
            chunks.append(Chunk(
                content=current_chunk.strip(),
                metadata={},
                chunk_index=chunk_index,
                char_start=current_start,
                char_end=current_start + len(current_chunk)
            ))
        
        return chunks
    
    def _split_by_paragraphs(self, text: str) -> List[str]:
        """按段落分割文本"""
        # 使用双换行符分割
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _split_long_text(self, text: str) -> List[Dict[str, Any]]:
        """分割长文本"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end >= len(text):
                chunks.append({
                    "content": text[start:].strip(),
                    "start": start,
                    "end": len(text)
                })
                break
            
            # 尝试找到合适的分隔符
            best_split = -1
            for sep in self.separators[1:]:  # 跳过段落分隔符
                pos = text.rfind(sep, start + self.chunk_size // 2, end)
                if pos != -1:
                    best_split = pos + len(sep)
                    break
            
            if best_split == -1:
                # 如果没找到合适的分隔符，就在chunk_size处强制分割
                best_split = end
            
            chunks.append({
                "content": text[start:best_split].strip(),
                "start": start,
                "end": best_split
            })
            start = best_split - self.chunk_overlap
            if start < 0:
                start = 0
        
        return chunks
    
    def clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留中文、英文、数字、常用标点）
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s.,!?;:()（）【】《》""''【】、。，！？；：]', '', text)
        return text.strip()
