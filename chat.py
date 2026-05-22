"""基础对话 - LangChain + Ollama 单轮/流式调用"""

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from config import OLLAMA_BASE_URL, DEFAULT_MODEL, MODEL_TEMPERATURE


def create_llm(model: str = DEFAULT_MODEL) -> ChatOllama:
    """创建 ChatOllama 实例"""
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=MODEL_TEMPERATURE,
    )


def chat_once(prompt: str, system_prompt: str = "你是一个有用的AI助手。") -> str:
    """单轮对话，返回完整响应"""
    llm = create_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    response = llm.invoke(messages)
    return response.content


def chat_stream(prompt: str, system_prompt: str = "你是一个有用的AI助手。"):
    """流式对话，逐块打印输出"""
    llm = create_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    print("AI: ", end="", flush=True)
    for chunk in llm.stream(messages):
        print(chunk.content, end="", flush=True)
    print()  # 换行


if __name__ == "__main__":
    # 示例1: 单轮调用
    print("=== 单轮调用 ===")
    result = chat_once("用一句话解释什么是大语言模型")
    print(f"AI: {result}\n")

    # 示例2: 流式输出
    print("=== 流式输出 ===")
    chat_stream("写一首关于编程的短诗")
