"""多轮对话 - 带上下文记忆的连续对话"""

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from config import OLLAMA_BASE_URL, DEFAULT_MODEL, MODEL_TEMPERATURE


class ChatSession:
    """多轮对话会话，自动维护历史记录"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        system_prompt: str = "你是一个有用的AI助手，请记住对话上下文。",
        max_history: int = 20,
    ):
        self.llm = ChatOllama(
            model=model,
            base_url=OLLAMA_BASE_URL,
            temperature=MODEL_TEMPERATURE,
        )
        self.messages = [SystemMessage(content=system_prompt)]
        self.max_history = max_history

    def chat(self, user_input: str) -> str:
        """发送消息并获取回复"""
        self.messages.append(HumanMessage(content=user_input))

        # 控制历史长度，保留 system prompt
        if len(self.messages) > self.max_history + 1:
            self.messages = [self.messages[0]] + self.messages[-(self.max_history):]

        response = self.llm.invoke(self.messages)
        self.messages.append(AIMessage(content=response.content))
        return response.content

    def chat_stream(self, user_input: str):
        """流式发送消息"""
        self.messages.append(HumanMessage(content=user_input))

        if len(self.messages) > self.max_history + 1:
            self.messages = [self.messages[0]] + self.messages[-(self.max_history):]

        full_response = ""
        print("AI: ", end="", flush=True)
        for chunk in self.llm.stream(self.messages):
            print(chunk.content, end="", flush=True)
            full_response += chunk.content
        print()

        self.messages.append(AIMessage(content=full_response))
        return full_response

    def clear(self):
        """清空对话历史，保留 system prompt"""
        self.messages = [self.messages[0]]
        print("对话历史已清空。")


def interactive_chat():
    """交互式多轮对话"""
    print("=" * 50)
    print("多轮对话模式（输入 'quit' 退出, 'clear' 清空历史）")
    print("=" * 50)

    session = ChatSession()

    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "clear":
            session.clear()
            continue

        session.chat_stream(user_input)


if __name__ == "__main__":
    interactive_chat()
