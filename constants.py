import os
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()   #加载env文件，用于后续读key

#设置向量数据库应该存到哪个文件夹
PERSIST_DIRECTORY = os.environ.get('PERSIST_DIRECTORY', 'db')

#
CHROMA_SETTINGS = Settings(
        persist_directory=PERSIST_DIRECTORY,   #把数据存到设置的文件夹
        anonymized_telemetry=False      #禁止数据库采集我的信息
)

# MiMo API配置
MIMO_API_KEY = os.getenv("MIMO_API_KEY")
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL")

# Deepseek API
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")

MODELS = {
        "MiMo" : {
                "mimo-v2.5" : {"model":"mimo-v2.5","api_key":MIMO_API_KEY,"api_url":MIMO_BASE_URL},
                "mimo-v2.5-pro" : {"model":"mimo-v2.5-pro","api_key":MIMO_API_KEY,"api_url":MIMO_BASE_URL},
                },
        "DeepSeek":{
                "deepseek-v4-flash" : {"model":"deepseek-v4-flash","api_key":DEEPSEEK_API_KEY,"api_url":DEEPSEEK_BASE_URL},
                "deepseek-v4-pro" : {"model":"deepseek-v4-pro","api_key":DEEPSEEK_API_KEY,"api_url":DEEPSEEK_BASE_URL},
                }
        }
