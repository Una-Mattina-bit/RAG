'''
实现离线部分：
1. 保存数据到chroma
2. 存储md5，防止重复存
'''
import hashlib
import os.path
from datetime import datetime

from langchain_chroma import Chroma 
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config_data as config


def check_md5(md5_str):
    if not os.path.exists(config.md5_path):
        open(config.md5_path, "w", encoding='utf-8').close()
        return False
    else:
        for line in open(config.md5_path, 'r', encoding='utf-8').readlines():
            line = line.strip()
            if line == md5_str:
                return True
        return False


def save_md5(md5_str):
    with open(config.md5_path, "a", encoding='utf-8') as f:
        f.write(md5_str + '\n')

def get_string_md5(input_str, encoding="utf-8"):
    str_bytes = input_str.encode(encoding=encoding) # 转换为字节数组
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    md5_hex = md5_obj.hexdigest() # 转为十六进制
    return md5_hex

class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(name=config.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory=config.persist_directory

        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,

        )

    def upload_by_str(self, data, filename):
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]内容已存储"
        if len(data) > config.max_split_char_number:
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks], #这批数据都是同一个metadata
        )
        save_md5(md5_hex)
        return "[成功]内容已成功存入向量库"

if __name__ == '__main__':
    service = KnowledgeBaseService()
    res = service.upload_by_str("testdata", "testfile")
    print(res)