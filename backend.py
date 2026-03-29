from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from typing import List
from langchain_core.embeddings import Embeddings
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import  RunnableParallel
from langchain_core.runnables.history import RunnableWithMessageHistory
#from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.chat_message_histories import FileChatMessageHistory
from operator import itemgetter
import os
#import json

# 长期记忆储存
history_dir = "chat_histories"
if not os.path.exists(history_dir):
    os.makedirs(history_dir)
def get_history_file_path(session_id: str) -> str:
    return os.path.join(history_dir, f"{session_id}.json")
# 记忆删除
def clear_session_history(session_id: str) -> bool:
    file_path = get_history_file_path(session_id)
    if os.path.exists(file_path):
        os.remove(file_path)
        return True
    return False

# 添加记忆
def get_session_history(session_id: str):
    file_path = get_history_file_path(session_id)
    return FileChatMessageHistory(file_path)

def qa_agent(openai_api_key,user_id,upload_file,question,model_name):
    # 读取
    file_content = upload_file.read() #读取用户上传的文件（此处变成二进制内容）
    temp_file_path = "temp_file" #读取后的文件保存的路径
    with open(temp_file_path, "wb") as f:
        f.write(file_content)


    # 加载
    loader = PyPDFLoader(temp_file_path)
    docs = loader.load()
    # 分割
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n", "。", "！", "？", "，", "、", ""]
    )
    texts = text_splitter.split_documents(docs)
    # 嵌入+储存
    class OllamaEmbeddings(Embeddings):
        def __init__(self, model: str = "bge-m3"):
            self.model = model

        def _get_embedding(self, text: str) -> List[float]:
            """调用 Ollama API 获取单个文本的向量"""
            response = ollama.embeddings(model=self.model, prompt=text)
            return response["embedding"]

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            """批量获取文档向量（用于索引）"""
            return [self._get_embedding(text) for text in texts]

        def embed_query(self, text: str) -> List[float]:
            """获取查询向量（用于检索）"""
            return self._get_embedding(text)
    embeddings_model = OllamaEmbeddings()
    db = FAISS.from_documents(texts, embeddings_model)
    # 检索
    retriever = db.as_retriever()



    #提示词
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的问答助手。请基于提供的上下文片段和对话历史，回答用户的问题。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "上下文：{context}\n\n问题：{question}")
    ])
    #模型
    model = ChatOpenAI(model=model_name,
                       openai_api_base="https://api.deepseek.com/v1",
                       openai_api_key=openai_api_key)
    # 格式化函数（retrieved_docs叫形参）
    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)
    # 无记忆链（较之于之前的基础链在prompt前多了一个RP输入，就是问题和相关文档输入）
    RP = RunnableParallel({  # RunnableParallel表示并行处理
        "context": itemgetter("question") | retriever | format_docs,
        "question": itemgetter("question"),
        "history": itemgetter("history")  # 如果 prompt 需要历史消息
    })
    rag_chain = RP | prompt | model
    # 包装带记忆的链
    rag_with_memory = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history"
    )
    # 调用
    response = rag_with_memory.invoke(
        {"question": question},
        config={"configurable": {"session_id": user_id}}
    )
    return response.content


#测试
# import os
# answer=qa_agent(openai_api_key=os.getenv("DEEPSEEK_API_KEY"),user_id="CXY",
#          temp_file_path="C:/Users/陈星雨/Desktop/终稿论文及答辩材料/测试文档.pdf",
#          question="这篇论文主要研究什么。用50字概括。")
# print(answer)

