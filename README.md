# LCAI - LangChain + Ollama 本地大模型调用

基于 LangChain 框架调用本地 Ollama 模型的 Python 项目。

## 项目结构

```
LCAI/
├── config.py              # 配置文件（模型名称、服务地址等）
├── chat.py                # 基础对话（单轮调用 + 流式输出）
├── chat_with_memory.py    # 多轮对话（带上下文记忆）
├── chain_example.py       # 链式调用（翻译/摘要/代码审查）
├── requirements.txt       # 依赖
└── README.md
```

## 前置条件

1. 安装并启动 [Ollama](https://ollama.com/)
2. 拉取模型：`ollama pull gpt-oss:20b`
3. 确认 Ollama 服务运行在 `http://localhost:11434`

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方式

### 1. 基础对话
```bash
python chat.py
```
- 单轮调用：一次性返回完整回复
- 流式输出：逐字打印，体验更好

### 2. 多轮对话（交互式）
```bash
python chat_with_memory.py
```
- 自动维护对话历史
- 输入 `clear` 清空历史
- 输入 `quit` 退出

### 3. 链式调用
```bash
python chain_example.py
```
- **翻译**：中英互译
- **摘要**：自动提取要点
- **代码审查**：AI 审查代码并提建议

## 配置说明

编辑 `config.py` 修改：
- `OLLAMA_BASE_URL`：Ollama 服务地址
- `DEFAULT_MODEL`：默认模型名称
- `MODEL_TEMPERATURE`：生成温度（0-1，越高越随机）

## 更新日志

### 2025-05-22
- 初始化项目
- 实现基础对话、多轮对话、链式调用三个模块
