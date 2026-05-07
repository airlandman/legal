import time
import random
from utils import logger
import traceback
# 确保安装了 langchain_community 和 langchain-core
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

# 导入日志记录模块，用于记录程序运行时的信息
# 导入时间模块，用于处理时间相关操作，如等待
# 从 utils.function_util 模块导入计时装饰器
# 导入随机数模块，用于生成随机数
class LargeLanguageModel:
    def __init__(self, api_url, api_key, temperature,model_name):
        # 初始化 ChatTongyi
        # 注意：ChatTongyi 通常需要 model_name 参数，如果默认不是 deepseek-v3，建议在这里指定
        self.openai_client = ChatTongyi(
            api_key = api_key,
            base_url=api_url,
            temperature=temperature,
            model = model_name
            # 如果这里不指定模型，调用时也无法通过 invoke 指定（LangChain 机制）
            # 建议在这里加上 model_name="deepseek-v3" 如果主要只用这个模型
        )
        self.model_name = model_name
        self.retries = 3

    # 使用计时装饰器，记录该方法的执行时间
    # 上下文对话方法
    def context_chat_completions(self, contexts,context_number):
        for i in range(self.retries):
            try:
                # 1. 构建消息列表 (LangChain 格式)
                messages = [SystemMessage(content="You are a helpful assistant.")]

                # 截取上下文
                if len(contexts) < context_number:
                    target_contexts = contexts
                else:
                    target_contexts = contexts[len(contexts) - context_number:len(contexts)]

                # 将字典格式转换为 LangChain 的 HumanMessage 对象
                for ctx in target_contexts:
                    if ctx['role'] == 'user':
                        messages.append(HumanMessage(content=ctx['content']))
                    elif ctx['role'] == 'assistant':
                        messages.append(SystemMessage(content=ctx['content']))  # 或者 AIMessage

                # 2. 调用 invoke (直接传入消息列表)
                # 注意：LangChain 的 invoke 不支持在调用时动态换 model，
                # model 必须在初始化 ChatTongyi(...) 时确定。
                response = self.openai_client.invoke(messages)

                # 3. 获取结果 (LangChain 返回的是 Message 对象，直接取 content)
                return response.content

            except Exception as err:
                logger.error(f"与模型交互时发生错误: {err}\n{traceback.format_exc()}")
                self.backoff()

    # 普通对话方法
    def chat_completions(self, prompt):
        for i in range(self.retries):
            try:
                # 1. 构建消息列表
                messages = [
                    SystemMessage(content="You are a helpful assistant."),
                    HumanMessage(content=prompt)
                ]
                print(f"调用模型{self.model_name}")
                # 2. 调用 invoke
                response = self.openai_client.invoke(messages)

                # 3. 返回内容
                return response.content

            except Exception as err:
                logger.error(f"与模型'{self.model_name}' 交互时发生错误: {err}")
                if i == self.retries - 1:
                    raise
                self.backoff()

    def backoff(self, wait=None):
        if wait is None:
            time.sleep(random.randint(1, 20))
        else:
            time.sleep(wait)


if __name__ == "__main__":
    api_key = ""
    base_url = ""
    test_temperature = 0.7

    # 初始化
    llm = LargeLanguageModel(base_url, api_key, test_temperature)

    test_prompt = "请介绍一下Python语言"

    try:
        result = llm.chat_completions(test_prompt)
        logger.info("模型返回结果:")
        logger.info(result)
    except Exception as e:
        logger.info(f"测试过程中发生错误: {e}")