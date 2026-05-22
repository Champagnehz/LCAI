"""LangChain 链式调用示例 - Prompt Template + Output Parser"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import OLLAMA_BASE_URL, DEFAULT_MODEL, MODEL_TEMPERATURE


def create_chain(template: str, input_variables: list[str]):
    """创建一个 LangChain 链: Prompt -> LLM -> OutputParser"""
    llm = ChatOllama(
        model=DEFAULT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=MODEL_TEMPERATURE,
    )
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    return chain


def translate(text: str, target_lang: str = "英文") -> str:
    """翻译示例"""
    chain = create_chain(
        template="请将以下内容翻译为{target_lang}，只输出翻译结果：\n\n{text}",
        input_variables=["target_lang", "text"],
    )
    return chain.invoke({"target_lang": target_lang, "text": text})


def summarize(text: str) -> str:
    """摘要示例"""
    chain = create_chain(
        template="请用3个要点总结以下内容：\n\n{text}",
        input_variables=["text"],
    )
    return chain.invoke({"text": text})


def code_review(code: str, language: str = "Python") -> str:
    """代码审查示例"""
    chain = create_chain(
        template="你是一位资深{language}开发者，请审查以下代码并给出改进建议：\n\n```{language}\n{code}\n```",
        input_variables=["language", "code"],
    )
    return chain.invoke({"language": language, "code": code})


if __name__ == "__main__":
    # 翻译
    print("=== 翻译 ===")
    result = translate("大语言模型正在改变软件开发的方式。", "英文")
    print(result)

    # 摘要
    print("\n=== 摘要 ===")
    long_text = """
    人工智能（AI）是计算机科学的一个分支，致力于创建能够模仿人类智能的系统。
    机器学习是AI的一个子集，它使计算机能够从数据中学习而无需明确编程。
    深度学习是机器学习的一个子集，使用多层神经网络来分析复杂的数据模式。
    大语言模型（LLM）是深度学习的最新发展，能够理解和生成自然语言文本。
    """
    result = summarize(long_text)
    print(result)

    # 代码审查
    print("\n=== 代码审查 ===")
    sample_code = """
def calc(x,y):
    if x>0:
        return x+y
    else:
        return x-y
    """
    result = code_review(sample_code)
    print(result)
