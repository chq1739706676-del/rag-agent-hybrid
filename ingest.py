#!/usr/bin/env python3
import os
import glob
import logging
from datetime import datetime
from typing import List
from multiprocessing import Pool
from tqdm import tqdm

# 设置日志记录
log_directory = 'logs'  # 这将在当前工作目录中创建或使用一个名为“logs”的目录。
os.makedirs(log_directory, exist_ok=True)   #递归创建log_directory目录，如果已经存在会顺延下去不报错
log_filename = datetime.now().strftime('%Y-%m-%d') + '_ingest.log'  #定义日志名字：方式为当前的年月日_ingest.log
#日志基础配置：名字为日志路径与日志名字拼起来，级别INFO不知道啥意思，format似乎是决定输出格式，格式为当前时间-日志级别-消息内容
logging.basicConfig(filename=os.path.join(log_directory, log_filename), level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# RAG管道设置，这些代码加载了项目RAG能读取到的各种各样文本的读取模块
from langchain_community.document_loaders import (
    CSVLoader,  #读取CSV表格
    EverNoteLoader,  #导入印象笔记 .enex
    PyMuPDFLoader,  #用来解析PDF文件的
    TextLoader, #基础加载器，加载txt,py,json等
    UnstructuredEmailLoader,  #解析电子邮件文件如 .eml 或 .msg
    UnstructuredEPubLoader,  #读常见的电子书格式 .epub
    UnstructuredHTMLLoader,  #读网页文件 .html
    UnstructuredMarkdownLoader, #用来读取Markdown格式
    UnstructuredODTLoader,  #读取office的默认格式.odt
    UnstructuredPowerPointLoader,   #读取PPT
    UnstructuredWordDocumentLoader, #用来读取Word文档
)

from langchain_text_splitters import RecursiveCharacterTextSplitter  #文本切分模块，决定切分片段有多少token
from langchain_chroma import Chroma   #本地向量数据库，本能部署，无需使用mysql等数据库就能存储
from langchain_huggingface import HuggingFaceEmbeddings  #向量转换器，讲切分好的文本转成向量
from langchain_core.documents import Document    #存储数据的结构体格式


#加载环境变量
persist_directory = os.environ.get('PERSIST_DIRECTORY', 'db')   #向量数据库存入PERSIST_DIRECTORY路径，没有就存入db
source_directory = os.environ.get('SOURCE_DIRECTORY', 'source_documents') #原始文本村存入SOURCE_DIRECTORY，没有就存入source_documents
embeddings_model_name = os.environ.get('EMBEDDINGS_MODEL_NAME', 'all-MiniLM-L6-v2')#嵌入模型名称，没有就设置为all-MiniLM-L6-v2
chunk_size = 500   #将文本切分为大小为chunk_size的块
chunk_overlap = 50  #两块文本之间有chunk_overlap大小的重叠部分

# 自定义文档加载器，总体来说就是加载文件，然后将内容以Document格式返回，邮件模式最容易出问题，因此单独弄一个类继承基类
class MyElmLoader(UnstructuredEmailLoader): #定义一个加载器，继承了UnstructuredEmailLoader，这个类可用于读取邮件

    def load(self) -> List[Document]:  #定义加载函数，无输入，输出为Document格式的数据

        try:
            try:    #如果一切正常，则使用UnstructuredEmailLoader类的load函数加载文件，然后加载结果赋给doc
                doc = UnstructuredEmailLoader.load(self)
            except ValueError as e: #如果异常
                if 'text/html content not found in email' in str(e):    #如果邮件里没有text和html
                    # Try plain text
                    self.unstructured_kwargs["content_source"]="text/plain" #把读取偏好从"HTML 格式"改成"纯文本格式"，然后重新尝试加载。相当于告诉加载器"别读 HTML 了，读纯文本吧"
                    doc = UnstructuredEmailLoader.load(self)
                else:
                    raise   #警报挂起
        except Exception as e:
            raise type(e)(f"{self.file_path}: {e}") from e  # 在异常消息中添加文件路径

        return doc


# 将文件扩展名映射到文档加载器及其参数 ， 决定哪种文件用哪个加载器
LOADER_MAPPING = {
    ".csv": (CSVLoader, {}),
    ".doc": (UnstructuredWordDocumentLoader, {}),
    ".docx": (UnstructuredWordDocumentLoader, {}),
    ".enex": (EverNoteLoader, {}),
    ".eml": (MyElmLoader, {}),
    ".epub": (UnstructuredEPubLoader, {}),
    ".html": (UnstructuredHTMLLoader, {}),
    ".md": (UnstructuredMarkdownLoader, {}),
    ".odt": (UnstructuredODTLoader, {}),
    ".pdf": (PyMuPDFLoader, {}),
    ".ppt": (UnstructuredPowerPointLoader, {}),
    ".pptx": (UnstructuredPowerPointLoader, {}),
    ".txt": (TextLoader, {"encoding": "utf8"}),
}


def load_single_document(file_path: str) -> List[Document]:   ########### 一个文件怎么被读成文本
    ext = "." + file_path.rsplit(".", 1)[-1]  #按照'.'拆分文件路径，从右向左拆，只拆一次，然后取最后一块前面加上'.'，得到文件格式后缀
    if ext in LOADER_MAPPING:   #如果在格式图里
        loader_class, loader_args = LOADER_MAPPING[ext] #用LOADER_MAPPING加载对应读取模块，第一个参数返回加载模块类，第二个为空字典
        loader = loader_class(file_path, **loader_args) #将文件路径以及loader_args字典内的内容解包发给加载模块，返回值给loader
        return loader.load() #将loader转成Document格式返回

    raise ValueError(f"Unsupported file extension '{ext}'")     #如果到这了，说明前面失败了，返回不支持扩展类型

def load_documents(source_dir: str, ignored_files: List[str] = []) -> List[Document]:
    all_files = []
    for ext in LOADER_MAPPING:  #将该路径的所有子目录中某后缀格式的文件全部提取出来，那为什么要提取所有LOADER_MAPPING的格式额？
        all_files.extend(
            glob.glob(os.path.join(source_dir, f"**/*{ext}"), recursive=True)
        )
    #如果all_files中的file_path不在跳过名单里，就拼到filtered_files列表里
    filtered_files = [file_path for file_path in all_files if file_path not in ignored_files]
    logging.info(f"Attempting to load {len(filtered_files)} files.")#在日志里添加消息：尝试加载len()个文件
    with Pool(processes=os.cpu_count()) as pool:    #获取cpu线程数量赋给processes，然后创造一个进程池，完毕后自动销毁
        results = []
        with tqdm(total=len(filtered_files), desc='Loading new documents', ncols=80) as pbar:#定义一个进度条显示进度
            #采用无序的方式，将filtered_files放进进程池，去执行load_single_document，加载完一个就返回一个，返回的内容给docs，i用来计数
            for i, docs in enumerate(pool.imap_unordered(load_single_document, filtered_files)):
                results.extend(docs)    #将docs拼接到结果里
                pbar.update()   #进度条更新
    logging.info(f"Successfully loaded {len(results)} documents.")  #日志显示进度
    return results  #返回解析文件结果，有一个疑问，这个函数的作用是，当传入多个文件时，一次将所有文件通过load_single_document去加载么？

def process_documents(ignored_files: List[str] = []) -> List[Document]:     #########— 文本怎么被切割成片段
    logging.info(f"Starting document processing from {source_directory}") # 日志显示开始处理原始文本
    documents = load_documents(source_directory, ignored_files) #将原始文本处理成Document格式返回
    if not documents:   #如果没有文件，日志提示没有文件
        logging.info("No new documents were found to load.")
        return
    logging.info(f"Loaded {len(documents)} new documents from {source_directory}") #日志显示加载len()个新文件
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)#创建text_splitter实例
    texts = text_splitter.split_documents(documents)#切分文件，切分结果给texts
    logging.info(f"Split into {len(texts)} chunks of text (max {chunk_size} tokens each).")#日志打印切分结果
    return texts    #返回切分结果

def does_vectorstore_exist(persist_directory: str) -> bool:
    """
    检查向量库是否存在
    """
    if os.path.exists(os.path.join(persist_directory, 'index')):#检查数据库存储路径是否有个index子文件夹
        #检查元数据与向量数据库是否都存在
        if os.path.exists(os.path.join(persist_directory, 'chroma-collections.parquet')) and os.path.exists(os.path.join(persist_directory, 'chroma-embeddings.parquet')):
            list_index_files = glob.glob(os.path.join(persist_directory, 'index/*.bin'))#打捞所有.bin与.pkl文件
            list_index_files += glob.glob(os.path.join(persist_directory, 'index/*.pkl'))
            # At least 3 documents are needed in a working vectorstore
            if len(list_index_files) > 3:
                return True
    return False    #数据库完好返回True，否则返回false

def main():         #########整个流程串起来：读文件 → 切割 → 生成向量 → 存入 Chroma
    embeddings = HuggingFaceEmbeddings(model_name=embeddings_model_name) #创建HuggingFaceEmbeddings类的实例实现文本 -> 向量

    if does_vectorstore_exist(persist_directory):   #如果向量库完好
        print(f"Appending to existing vectorstore at {persist_directory}") #打印信息
        #创建数据库实例db，路径为persist_directory，嵌入向量模型为embeddings，第三个可能是数据库存放文件夹？不太清楚
        db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        collection = db.get() #将数据库中数据全部取出
        texts = process_documents([metadata['source'] for metadata in collection['metadatas']])#似乎是指定某些数据不切分直接忽视？？？
        print(f"Creating embeddings. May take some minutes...")
        db.add_documents(texts) #将切分数据添加进数据库
    else:   #数据库不对，创建数据库
        print("Creating new vectorstore")
        texts = process_documents() #没有忽视的文件，全部切分
        print(f"Creating embeddings. May take some minutes...")
        db = Chroma.from_documents(texts, embeddings, persist_directory=persist_directory)#将元数据与向量存入Chroma数据库
    db.persist() #强制落盘保存
    db = None   #清空数据内存

    print(f"Ingestion complete! You can now run `make api` (or python api.py) to query your documents")


if __name__ == "__main__":
    main()
