from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory

import config_data as config
from vector_stores import VectorStoreService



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

        def format_for_retriever(value: dict) -> str:
            '''
            input: input[]
            return: dict[("input": xxx), ("context": xxx), ()]
            '''
            return ""

        def format_for_prompt_template(value: dict) -> dict:
            '''

            :param value:
            :return:
            '''
            return value
        def print_in(value):
            print("=="*10)
            print(value)
            return value
        chain = (
            {
                "input": RunnablePassthrough(),
                "context": print_in | retriever
            } | self.prompt_template | print_in | self.chat_model | StrOutputParser()
        )
        return chain

if __name__ == '__main__':
    res = RagService().chain.invoke("体重180斤，尺码推荐")
    print(res)
