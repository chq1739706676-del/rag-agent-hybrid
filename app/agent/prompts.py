"""Agent 节点使用的提示词模板。"""

ROUTER_PROMPT_TEMPLATE: str = (
    "根据以下检索到的文档内容，判断是否足够回答用户的问题。\n"
    "如果文档内容跟问题相关且信息充分，回答'够用'。\n"
    "如果文档中没有相关内容或信息不足，回答'需要搜索'。\n\n"
    "检索到的文档：\n{context}\n\n"
    "用户问题：{query}\n\n"
    "判断结果（只回答'够用'或'需要搜索'）："
)

WEB_ANSWER_PROMPT_TEMPLATE: str = (
    "你是一个知识丰富的AI助手。{history}"
    "请根据以下信息回答用户的问题。如果信息不足，请用自己的知识补充。\n\n"
    "{context}\n\n问题：{query}\n\n回答："
)

RAG_ANSWER_PROMPT_TEMPLATE: str = (
    "{system_prompt}\n{history}\n{context}\n--- 内容结束 ---\n\n"
    "请根据以上文档内容回答以下问题。\n\n"
    "问题：{query}\n\n回答："
)

CHAT_STREAM_JUDGE_PROMPT: str = (
    "判断用户的问题是否需要联网搜索最新信息才能准确回答。\n"
    "如果问题是关于你的身份、能力、通用知识等，回答'不需要'。\n"
    "如果问题涉及最新事件、实时数据、具体新闻、股票等，回答'需要'。\n\n"
    "用户问题：{query}\n\n"
    "判断结果（只回答'需要'或'不需要'）："
)
