#!/usr/bin/env python3
import os
import glob
import logging
from datetime import datetime
from typing import List
from multiprocessing import Pool
from tqdm import tqdm

# 日志配置延迟到 main() 中执行，避免 import 时产生副作用
log_directory = 'logs'
log_filename = datetime.now().strftime('%Y-%m-%d') + '_ingest.log'


def _setup_logging():
    """配置日志，仅在直接运行 ingest.py 时调用。"""
    os.makedirs(log_directory, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_directory, log_filename),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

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

from langchain_chroma import Chroma   #本地向量数据库，本能部署，无需使用mysql等数据库就能存储
from langchain_huggingface import HuggingFaceEmbeddings  #向量转换器，讲切分好的文本转成向量
from langchain_core.documents import Document    #存储数据的结构体格式


import config
persist_directory = config.PERSIST_DIRECTORY
source_directory = config.SOURCE_DIRECTORY
embeddings_model_name = config.EMBEDDINGS_MODEL_NAME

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

def load_documents(source_dir: str, ignored_files: List[str] | None = None) -> List[Document]:
    if ignored_files is None:
        ignored_files = []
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

def process_documents(ignored_files: List[str] | None = None) -> tuple[List[Document], dict]:
    """Split documents into small chunks (for embedding) and large chunks (for context).

    Returns:
        (small_chunks, parent_store) where parent_store maps parent_id -> large chunk content.
    """
    if ignored_files is None:
        ignored_files = []
    logging.info(f"Starting document processing from {source_directory}")
    documents = load_documents(source_directory, ignored_files)
    if not documents:
        logging.info("No new documents were found to load.")
        return [], {}
    logging.info(f"Loaded {len(documents)} new documents from {source_directory}")

    from app.utils import dual_chunk_document

    small_chunks, parent_store = dual_chunk_document(
        documents,
        small_size=config.SMALL_CHUNK_SIZE,
        small_overlap=config.SMALL_CHUNK_OVERLAP,
        large_size=config.LARGE_CHUNK_SIZE,
        large_overlap=config.LARGE_CHUNK_OVERLAP,
    )

    logging.info(f"Split into {len(small_chunks)} small chunks, {len(parent_store)} parent chunks")
    return small_chunks, parent_store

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
    _setup_logging()
    embeddings = HuggingFaceEmbeddings(model_name=embeddings_model_name) #创建HuggingFaceEmbeddings类的实例实现文本 -> 向量

    if does_vectorstore_exist(persist_directory):   #如果向量库完好
        print(f"Appending to existing vectorstore at {persist_directory}") #打印信息
        #创建数据库实例db，路径为persist_directory，嵌入向量模型为embeddings，第三个可能是数据库存放文件夹？不太清楚
        db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        collection = db.get() #将数据库中数据全部取出
        small_chunks, parent_store = process_documents([metadata['source'] for metadata in collection['metadatas']])
        print(f"Creating embeddings. May take some minutes...")
        if small_chunks:
            db.add_documents(small_chunks)
        from app.retrieval.chunk_store import merge_parent_chunks
        merge_parent_chunks(parent_store)
    else:   #数据库不对，创建数据库
        print("Creating new vectorstore")
        small_chunks, parent_store = process_documents()
        print(f"Creating embeddings. May take some minutes...")
        db = Chroma.from_documents(small_chunks, embeddings, persist_directory=persist_directory)
        from app.retrieval.chunk_store import save_parent_chunks
        save_parent_chunks(parent_store)
    db.persist() #强制落盘保存
    db = None   #清空数据内存

    print(f"Ingestion complete! You can now run `python main.py` to query your documents")


if __name__ == "__main__":
    main()
