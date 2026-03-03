from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory

import config_data as config
from config_data import session_config
from vector_stores import VectorStoreService
import file_history_store



class RagService(object):

    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的参考资料为主"
                 "简洁和专业地回答用户问题。参考资料：{context}"),     #python特性，无需换行符
                ("system", "并且我提供用户的对话历史记录如下："),
                #MessagesPlaceholder("history"),     #history占位符
                ("user", "请回答用户提问：{input}")

            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            '''

            :param docs:
            :return: 参考文档str
            '''
            if not docs:
                return "无相关参考资料"

            formatted_str = ''
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"

            return formatted_str

        def format_for_retriever(value: dict) -> str:
            '''
            :param value: {"input": xxx, "history": yyy}
            :return: xxx
            '''
            return value["input"]

        def format_for_prompt_template(value: dict) -> dict:
            '''

            :param value: {{input, history}, context}
            :return: {input, context, history}
            '''
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        # 如果左侧已经是Runnable类，则右侧函数会隐式转换为RunnableLambda
        chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(format_for_retriever) | retriever | format_document
            } | RunnableLambda(format_for_prompt_template) | self.prompt_template  | self.chat_model | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            file_history_store.get_history,
            input_messages_key="input",
            history_messages_key="history"
        )
        return conversation_chain

if __name__ == '__main__':
    session_config = {
        "configurable" : {
            "session_id": "user_001"
    }
    }
    res = RagService().chain.invoke({"input": "体重180斤， 尺码推荐"}, session_config)
    print(res)
