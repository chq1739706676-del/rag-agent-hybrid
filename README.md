# rag-agent-hybrid

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/Chroma-vector_store-FF6B35)](https://www.trychroma.com/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**一个基于 RAG（检索增强生成）的本地知识库问答系统，支持多模型切换和联网搜索。**

将文档放入文件夹，系统会自动向量化存储到 Chroma 数据库，通过 API 或 Streamlit UI 进行智能问答。当本地文档不足以回答问题时，会自动联网搜索补充信息。

---

## 主要功能

### 1. RAG 智能问答（`POST /ask`）
- **混合检索**：结合向量相似度搜索（Chroma）与 BM25 关键词搜索，合并去重
- **重排序**：通过 `BAAI/bge-reranker-base` 交叉编码器对候选文档进行精排
- **自动路由**：LLM 自动判断检索到的文档是否足够回答问题，不够时自动联网搜索
- **智能来源展示**：回答引用的来源会根据实际情况显示——文档够用时展示知识库文档，联网搜索时展示搜索结果
- **流式响应**：SSE 实时流式输出，仅输出最终回答，不包含路由判断等中间过程
- **对话记忆**：RAG 模式基于 LangGraph InMemorySaver 管理对话状态，按 `thread_id` 自动保存和恢复历史（重启后清空）

### 2. 基础对话（`POST /chat_stream`）
- 直接与 LLM 对话，不经过文档检索
- 流式输出响应
- 支持自动联网搜索判断
- 独立的对话记忆管理（按 `thread_id` 保存，重启后清空）

### 3. 文档摘要（`POST /summarize`）
- 支持对单个文件或全部文档生成摘要

### 4. 文件管理
- `POST /ingest` — 上传并入库文档（支持多种格式）
- `GET /files` — 查看已入库文件及分块数量
- `DELETE /files/<name>` — 删除指定文件及其向量数据

### 5. Streamlit 聊天界面
- 四种模式：RAG 搜索、段落检索、基础对话、文档摘要
- 侧边栏切换模型提供商（MiMo / DeepSeek）
- 文件上传与管理
- 可展开的引用来源展示

---

## 环境配置

### 前置要求

- **Python 3.11+**

### 1. 克隆项目

```bash
git clone https://github.com/your-username/rag-agent-hybrid.git
cd rag-agent-hybrid
```

### 2. 安装依赖

```bash
make install
```

或手动操作：

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 配置环境变量

复制示例文件并填入你的 API Key：

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API Key 和对应地址：

| 变量名 | 说明 |
|---|---|
| `MIMO_API_KEY` / `MIMO_BASE_URL` | MiMo 模型配置 |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` | DeepSeek 模型配置 |
| `TAVILY_API_KEY` | Tavily 搜索 API Key（联网搜索功能，可选） |

> **提示**：
> - 项目默认集成了 MiMo 和 DeepSeek 两个提供商，根据需要配置其中一个即可。
> - 如果你想使用其他 OpenAI 兼容的 API 供应商（如 OpenAI、智谱、月之暗面等），可以在 `.env` 中添加对应的 Key 和地址，并在 `constants.py` 的 `MODELS` 字典中注册即可。所有模型均通过 `ChatOpenAI` 调用，兼容任何 OpenAI 格式的 API。
> - Tavily API Key 仅在需要联网搜索时使用。

---

## 启动项目

### 方式一：使用 Makefile（推荐）

```bash
make install      # 创建虚拟环境，安装依赖
make ingest       # 将 source_documents/ 中的文档向量化存入 db/
make run          # 启动 API（端口 5001）和 Streamlit UI（端口 8501）
```

### 方式二：手动启动

```bash
# 1. 向量化文档
python ingest.py

# 2. 启动 API 服务
python api.py

# 3. 新开终端，启动 Streamlit UI
streamlit run ui/streamlit_app.py
```

### 方式三：Docker

```bash
make docker
```

### 访问

- **Streamlit UI**：http://localhost:8501
- **API 服务**：http://localhost:5001
- **健康检查**：http://localhost:5001/health

---

## API 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查 |
| `POST` | `/ask` | RAG 问答（检索 + 生成） |
| `POST` | `/chat_stream` | 基础对话（流式） |
| `POST` | `/summarize` | 文档摘要 |
| `GET` | `/files` | 查看已入库文件 |
| `POST` | `/ingest` | 上传并入库文档 |
| `DELETE` | `/files/<name>` | 删除文件 |

---

## 支持的文档格式

`.csv`, `.doc`, `.docx`, `.enex`, `.eml`, `.epub`, `.html`, `.md`, `.odt`, `.pdf`, `.ppt`, `.pptx`, `.txt`

将文件放入 `source_documents/` 目录后运行 `make ingest`，或通过 UI/API 上传。

---

## 致谢

本项目基于 [yashyaadav/ollama-rag-api](https://github.com/yashyaadav/ollama-rag-api) 开发。

---

## License

Apache License 2.0 — 详见 [LICENSE](LICENSE)
