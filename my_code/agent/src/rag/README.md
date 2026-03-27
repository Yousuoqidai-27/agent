# RAG 模块

基于 ChromaDB 和 LangChain 的检索增强生成 (RAG) 系统。

## 功能特性

- 文档加载和智能分块
- 向量存储和相似度检索
- 支持多种嵌入模型 (Dummy, HuggingFace, OpenAI, 智谱AI)
- 命令行工具方便管理
- 完整的数据摄入和检索 API

## 项目结构

```
src/rag/
├── __init__.py           # 模块导出
├── vectorstore.py        # ChromaDB 向量数据库管理
├── document_processor.py # 文档处理器（分块、清洗）
├── embedding.py          # 嵌入模型（支持多种后端）
├── retriever.py          # 检索器（支持重排序）
├── rag.py               # RAG 系统主模块
├── cli.py               # 命令行工具
├── ingest.py           # 数据摄入脚本
└── test_rag.py         # 测试脚本
```

## 快速开始

### 1. 安装依赖

```bash
pip install chromadb
pip install -r requirements.txt
```

### 2. 摄入文档

```bash
# 使用默认配置摄入文档
python src/rag/ingest.py

# 或使用命令行
python -m src.rag.cli ingest --file data/rag/apple.txt
```

### 3. 检索文档

```bash
# 查询相关文档
python -m src.rag.cli retrieve "如何截图" --top-k 3

# 获取上下文
python -m src.rag.cli context "Siri 怎么用" --max-length 1000
```

### 4. 查看系统状态

```bash
python -m src.rag.cli stats
```

## 使用示例

### Python API

```python
from src.rag.rag import RAGSystem, get_rag_system

# 方式一：创建新系统
rag = RAGSystem(
    persist_directory="data/chroma_db",
    collection_name="my_docs",
    embedding_type="dummy"  # 可选: dummy, huggingface, openai, zhipuai
)

# 方式二：获取单例
rag = get_rag_system(
    persist_directory="data/chroma_db",
    collection_name="my_docs"
)

# 摄入文档
rag.ingest_file("data/rag/apple.txt", metadata={"title": "iPhone手册"})

# 检索
results = rag.retrieve("如何截图", top_k=3)
for r in results:
    print(f"相似度: {r['score']:.4f}")
    print(f"内容: {r['content'][:100]}...")

# 获取上下文（用于 RAG 回答）
context = rag.get_context("Siri 怎么唤醒", max_length=2000)
```

### 命令行工具

```bash
# 摄入文件
python -m src.rag.cli ingest --file data/rag/apple.txt
python -m src.rag.cli ingest --directory data/rag --pattern "*.txt"

# 检索
python -m src.rag.cli retrieve "电池耗电快" --top-k 5

# 获取上下文
python -m src.rag.cli context "截图" --max-length 1000

# 统计信息
python -m src.rag.cli stats

# 清空数据库
python -m src.rag.cli clear
```

## 嵌入模型

### DummyEmbedding (默认)
基于内容的简单嵌入，无需额外依赖，适合测试。

### HuggingFaceEmbedding
使用 sentence-transformers 模型：
```python
from src.rag.embedding import HuggingFaceEmbedding
from src.rag.rag import RAGSystem

embedding = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
rag = RAGSystem(embedding_model=embedding)
```

### OpenAIEmbedding
使用 OpenAI 的 text-embedding 模型：
```bash
export OPENAI_API_KEY="your-api-key"
```
```python
from src.rag.rag import get_rag_system
rag = get_rag_system(embedding_type="openai")
```

### ZhipuAIEmbedding
使用智谱 AI 的 embedding 模型：
```bash
export ZHIPUAI_API_KEY="your-api-key"
```
```python
from src.rag.rag import get_rag_system
rag = get_rag_system(embedding_type="zhipuai")
```

## 配置参数

### RAGSystem
- `persist_directory`: 向量数据库持久化目录 (默认: "data/chroma_db")
- `collection_name`: 集合名称 (默认: "documents")
- `embedding_model`: 嵌入模型实例
- `chunk_size`: 分块大小，字符数 (默认: 500)
- `chunk_overlap`: 分块重叠大小 (默认: 50)
- `top_k`: 默认检索结果数 (默认: 5)

### DocumentProcessor
- `chunk_size`: 每个块的目标字符数
- `chunk_overlap`: 相邻块之间的重叠字符数
- `separators`: 分隔符列表，按优先级排序

## 数据目录

- `data/chroma_db/`: ChromaDB 向量数据库持久化目录
- `data/rag/`: 源文档目录
