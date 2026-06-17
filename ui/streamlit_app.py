import os

import requests
import streamlit as st

st.set_page_config(page_title="rag-agent-hybrid", page_icon="🦙", layout="wide")

API_URL = os.getenv("API_URL", "http://localhost:5001")

SUPPORTED_EXTS = [
    "pdf", "txt", "md", "docx", "doc", "csv",
    "html", "pptx", "ppt", "epub", "odt", "eml", "enex", "msg",
]


@st.cache_data(ttl=60)
def fetch_models() -> dict[str, list[str]]:
    """从后端 /models 接口获取供应商及模型列表，缓存 60 秒。"""
    try:
        resp = requests.get(f"{API_URL}/models", timeout=5)
        resp.raise_for_status()
        return resp.json().get("models", {})
    except Exception:
        return {}


MODELS = fetch_models()
if not MODELS:
    MODELS = {
        "MiMo": ["mimo-v2.5", "mimo-v2.5-pro"],
        "DeepSeek": ["deepseek-v4-flash", "deepseek-v4-pro"],
    }

st.markdown(
    """
<style>
  .ora-banner {
    background: linear-gradient(90deg, #d4c8f7 0%, #c5b5f7 100%);
    padding: 22px;
    border-radius: 10px;
    margin-bottom: 20px;
    text-align: center;
  }
  .ora-banner h1 {
    color: #1a1a2e;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-weight: 700;
    letter-spacing: 4px;
    margin: 0;
    font-size: 26px;
  }
  .ora-model-bar {
    background: #f3eefb;
    padding: 10px 14px;
    border-radius: 6px;
    margin-bottom: 16px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 13px;
    color: #2a2540;
  }
  section[data-testid="stSidebar"] .stRadio > label { font-weight: 600; }
  section[data-testid="stSidebar"] hr { margin: 12px 0; }
</style>
<div class="ora-banner">
  <h1>🦙 &nbsp; rag-agent-hybrid </h1>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------- API client ---------------------------

def api_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except Exception:
        return None


def api_list_files():
    try:
        return requests.get(f"{API_URL}/files", timeout=5).json().get("files", [])
    except Exception:
        return []


def api_upload(uploaded_file):
    files = {"file": (uploaded_file.name, uploaded_file.getbuffer(), uploaded_file.type or "application/octet-stream")}
    return requests.post(f"{API_URL}/ingest", files=files, timeout=600)


def api_delete(filename: str):
    return requests.delete(f"{API_URL}/files/{filename}", timeout=60)


def api_ask(query: str, provider: str, model: str, thread_id: str):
    return requests.post(f"{API_URL}/ask", json={"query": query, "thread_id": thread_id, "provider": provider, "model": model}, stream=True, timeout=300)

def parse_sse(response):
    docs = None
    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        content = line[5:].strip()
        if content == "[DONE]":
            break
        if content.startswith("[SOURCES]"):
            import json
            try:
                docs = json.loads(content[9:])
            except Exception:
                docs = []
        else:
            yield content, docs

def api_chat_stream(query: str, provider: str, model: str, thread_id: str):
    return requests.post(
        f"{API_URL}/chat_stream",
        json={"query": query, "thread_id": thread_id, "provider": provider, "model": model},
        stream=True,
        timeout=300,
    )


def api_summarize(provider: str, model: str , file: str | None = None):
    body = {"provider": provider, "model": model}
    if file:
        body["file"] = file
    return requests.post(f"{API_URL}/summarize", json=body, timeout=600).json()


# --------------------------- session state ---------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "pending_mode" not in st.session_state:
    st.session_state.pending_mode = None
if "thread_id" not in st.session_state:
    import uuid
    st.session_state.thread_id = str(uuid.uuid4())


# --------------------------- sidebar ---------------------------

with st.sidebar:
    st.subheader("模式")
    mode_options = ["RAG检索", "段落检索", "基础模式", "总结摘要"]
    mode = st.radio("模式", mode_options, index=0, label_visibility="collapsed")
    mode_help = {
        "RAG检索": "基于导入的文档，检索相关片段并生成回答",
        "段落检索": "仅检索相关片段，不生成回答",
        "基础模式": "直接与模型对话，不检索文档",
        "总结摘要": "对指定文件（或全部文件）生成摘要",
    }
    st.caption(mode_help[mode])

    st.subheader("模型选择")
    provider = st.selectbox("厂商", list(MODELS.keys()), label_visibility="collapsed")
    model = st.selectbox("模型", MODELS[provider], label_visibility="collapsed")

    st.divider()

    st.subheader("上传文件")
    uploaded = st.file_uploader(
        "上传",
        accept_multiple_files=True,
        label_visibility="collapsed",
        type=SUPPORTED_EXTS,
    )
    if uploaded:
        if st.button("将文件导入数据库", type="primary", use_container_width=True):
            ok, fail = 0, 0
            with st.spinner(f"正在上传 {len(uploaded)} 个文件…"):
                for f in uploaded:
                    try:
                        r = api_upload(f)
                        if r.status_code == 200:
                            ok += 1
                        else:
                            fail += 1
                            st.error(f"{f.name}: {r.json().get('error', r.text)}")
                    except Exception as e:
                        fail += 1
                        st.error(f"{f.name}: {e}")
            if ok:
                st.success(f"成功导入 {ok} 个文件")
            if fail == 0:
                st.rerun()

    st.divider()

    st.subheader("已导入文件")
    files = api_list_files()
    if not files:
        st.info("还没有文件，请在上方上传")
        selected_file = None
    else:
        for f in files:
            cols = st.columns([6, 2, 1])
            cols[0].markdown(f"📄 `{f['name']}`")
            cols[1].caption(f"{f['chunks']} 个区块")
            if cols[2].button("✕", key=f"del_{f['name']}", help=f"删除 {f['name']}"):
                with st.spinner(f"正在删除 {f['name']}…"):
                    api_delete(f["name"])
                st.rerun()

        if st.button("🗑️ 删除所有文件", use_container_width=True, type="secondary"):
            with st.spinner("正在删除所有文件…"):
                for f in files:
                    api_delete(f["name"])
            st.rerun()

    # Selector used by Summarize mode (and could power future per-file ask)
    selected_file = None
    if files and mode == "总结摘要":
        st.divider()
        st.subheader("摘要目标")
        choices = ["(全部文件)"] + [f["name"] for f in files]
        choice = st.selectbox("选择文件或摘要全部", choices, label_visibility="collapsed")
        selected_file = None if choice == "(全部文件)" else choice

    st.divider()

    h = api_health()
    if h:
        st.success(f"✅ API 在线 — `{provider}/{model}`")
    else:
        st.error(f"❌ API 无法访问 {API_URL}")
        if st.button("🔄 重新检查", use_container_width=True, key="recheck_health"):
            st.rerun()
    st.markdown(f"- [API 文档]({API_URL}/docs)")


# --------------------------- model info bar ---------------------------

model_name = (h or {}).get("model", "unknown")
st.markdown(
    f"""<div class="ora-model-bar">💬 &nbsp; 厂商: <b>{provider}</b> &nbsp;|&nbsp; """
    f"""模型: <b>{model}</b> &nbsp;|&nbsp; 模式: <b>{mode}</b></div>""",
    unsafe_allow_html=True,
)


# --------------------------- chat rendering ---------------------------

def render_sources(documents):
    if not documents:
        return
    with st.expander(f"📚 文件来源 ({len(documents)})"):
        for i, d in enumerate(documents, 1):
            st.markdown(f"**{i}. {d['source']}**")
            snippet = d["content"][:500] + ("…" if len(d["content"]) > 500 else "")
            st.code(snippet)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("documents") or [])


# --------------------------- query dispatcher ---------------------------

def fire_query(prompt, run_mode, target_file, provider, model, thread_id, append_user_msg):
    if append_user_msg:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):   #创建用户聊天气泡框，将用户的话用markdown渲染出来
            st.markdown(prompt)

    with st.chat_message("assistant"):  #创建AI的聊天气泡框
            try:
                docs = []
                if run_mode in ["RAG检索", "段落检索"]:
                    response = api_ask(prompt, provider, model, thread_id)
                    answer_placeholder = st.empty()
                    full_answer = ""
                    docs = []
                    for text_chunk, chunk_docs in parse_sse(response):
                        if chunk_docs:
                            docs = chunk_docs
                        full_answer += text_chunk
                        answer_placeholder.markdown(full_answer)
                    if run_mode == "段落检索":
                        full_answer = f"_检索模式 — 共检索到 {len(docs)} 个区块 "
                        answer_placeholder.markdown(full_answer)
                    answer = full_answer
                elif run_mode == "基础模式":
                    response = api_chat_stream(prompt, provider, model, thread_id)
                    answer_placeholder = st.empty()
                    full_answer = ""
                    for text_chunk, _ in parse_sse(response):
                        full_answer += text_chunk
                        answer_placeholder.markdown(full_answer)
                    answer = full_answer
                elif run_mode == "总结摘要":
                    data = api_summarize(provider, model, target_file)
                    truncated = " _(已截断)_" if data.get("truncated") else ""
                    scope = data.get("file", "all")
                    answer = (
                        f"**`{scope}` 的摘要** "
                        f"(使用了 {data.get('chunks_used', '?')} 个区块{truncated})\n\n"
                        f"{data.get('answer', '(无回答)')}"
                    )
                else:
                    answer = f"未知模式: {run_mode}"

                if run_mode == "总结摘要":
                    st.markdown(answer)
                render_sources(docs)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "documents": docs}
                )
            except Exception as e:
                err = f"请求失败: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})


pending_q = st.session_state.pending_query
pending_m = st.session_state.pending_mode
st.session_state.pending_query = None
st.session_state.pending_mode = None

# Summarize mode auto-fires on click (no chat input needed)
if mode == "总结摘要":
    if st.button("📝 生成摘要", type="primary"):
        scope = selected_file or "all files"
        fire_query(f"请总结 {scope}", "总结摘要", selected_file, provider , model, st.session_state.thread_id, append_user_msg=True)

prompt = st.chat_input(
    "输入你的问题…" if mode != "总结摘要" else "(摘要模式 — 请使用上方按钮)",
    disabled=(mode == "总结摘要"),
)

if pending_q:
    fire_query(pending_q, pending_m or mode, selected_file,provider, model, st.session_state.thread_id, append_user_msg=False)
elif prompt:
    fire_query(prompt, mode, selected_file,provider, model, st.session_state.thread_id, append_user_msg=True)


# --------------------------- retry / undo / clear ---------------------------

def last_user_query():
    for m in reversed(st.session_state.messages):
        if m["role"] == "user":
            return m["content"]
    return None


col_retry, col_undo, col_clear = st.columns(3)

if col_retry.button(
    "🔄 重试",
    use_container_width=True,
    disabled=last_user_query() is None,
    help="Re-run the last question with the current model + mode",
):
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages.pop()
    st.session_state.pending_query = last_user_query()
    st.session_state.pending_mode = mode
    st.rerun()

if col_undo.button(
    "↩️ 撤销",
    use_container_width=True,
    disabled=not st.session_state.messages,
    help="Remove the last question and its answer",
):
    while (
        st.session_state.messages
        and st.session_state.messages[-1]["role"] == "assistant"
    ):
        st.session_state.messages.pop()
    if st.session_state.messages:
        st.session_state.messages.pop()
    st.rerun()


if col_clear.button(
    "🗑️ 清空",
    use_container_width=True,
    disabled=not st.session_state.messages,
    help="清空聊天记录",
):
    st.session_state.messages = []
    st.rer