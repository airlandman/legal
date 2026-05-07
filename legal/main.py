from models import LargeLanguageModel
import os
from utils import logger

api_key = os.getenv("DASHSCOPE_API_KEY")
api_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
model_temperature = 0.1
model_top_p = 0.8
model_name = "qwen-max"
model = LargeLanguageModel(api_url, api_key, temperature=model_temperature, top_p=model_top_p,model_name=model_name)

query = "劳动法是什么时候制定的"

try:
    result = model.chat_completions(query)
    logger.info("模型返回结果:")
    logger.info(result)
except Exception as e:
    logger.info(f"测试过程中发生错误: {e}")