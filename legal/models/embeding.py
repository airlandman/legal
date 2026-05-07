from langchain_community.embeddings import DashScopeEmbeddings
from utils import logger
import os


def get_embedding_model():
    # 1. 获取 API Key，增加检查防止报错
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("❌ 错误：未找到环境变量 DASHSCOPE_API_KEY，请检查配置。")

    # 2. 初始化模型
    return DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=api_key
    )