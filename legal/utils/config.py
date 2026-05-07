import os
import sys

from dotenv import load_dotenv

#加载.env文件中的环境变量
load_dotenv()

#日志配置
logger_level = os.getenv("logger_level","DEBUG")

#千问问答模型配置（处理法律问答环节）
model_name = os.getenv("model_name","qwen-max")
model_temperature = os.getenv("model_temperature",0.1)
model_api_key = os.getenv("model_api_key")
model_base_url = os.getenv("model_base_url")

#RAG数据库查询配置
top_K = os.getenv("top_K",5)
top_P = os.getenv("top_P",0.8)

#处理环境变量中无api_key的情况（api_key较为重要且为必填项，需确保其存在）
if model_api_key is None:
    model_api_key = os.getenv("DASHSCOPE_API_KEY")
if model_api_key is None:
    model_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
