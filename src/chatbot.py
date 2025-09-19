# import os
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain.chains import ConversationalRetrievalChain
# from langchain.memory import ConversationBufferMemory
# from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

# DB_PATH = "vectordb/"
# from langchain.memory import ConversationBufferMemory
# from langchain.callbacks.base import BaseCallbackHandler
# import streamlit as st

# # ✅ Streaming callback handler
# class StreamHandler(BaseCallbackHandler):
#     def __init__(self, container):
#         self.container = container
#         self.text = ""

#     def on_llm_new_token(self, token: str, **kwargs):
#         self.text += token
#         self.container.markdown(self.text + "▌")  # live typing effect

#     def on_llm_end(self, *args, **kwargs):
#         self.container.markdown(self.text) 
# class CustomConversationMemory(ConversationBufferMemory):
#     def _get_input_output(self, inputs, outputs):
#         # Sirf "answer" ko extract karo
#         answer = outputs.get("answer", "")
#         return super()._get_input_output(inputs, {"output": answer})

# def get_chatbot():
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
#     print("✅ HuggingFace Embeddings Loaded")

#     vectordb = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
#     print("✅ FAISS DB Loaded Successfully")
#     retriever = vectordb.as_retriever(search_kwargs={"k": 3})
#     print("🔍 Retriever Created with k=1")
#     print("🤖 Initializing Gemini LLM...")


#     llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyAEmQThEpPRhchZiWN5UQt_LF3cEbNYgEE")
#     print("✅ LLM Initialized")

#     memory = CustomConversationMemory(memory_key="chat_history", return_messages=True)
#     print("🧠 Memory Buffer Initialized")

#     qa = ConversationalRetrievalChain.from_llm(
#         llm=llm,
#         retriever=retriever,
#         memory=memory,
#         return_source_documents=True,
#         output_key="answer"
#     )
#     print("✅ ConversationalRetrievalChain Ready")

#     return qa
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.callbacks.base import BaseCallbackHandler

DB_PATH = "vectordb/"

# ✅ Streaming Handler
class StreamHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs):
        self.text += token
        self.container.markdown(self.text + "▌")  # live typing effect

    def on_llm_end(self, *args, **kwargs):
        self.container.markdown(self.text)  # final response clean

# ✅ Custom Memory
class CustomConversationMemory(ConversationBufferMemory):
    def _get_input_output(self, inputs, outputs):
        answer = outputs.get("answer", "")
        return super()._get_input_output(inputs, {"output": answer})

def get_chatbot():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vectordb = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # ✅ LLM with Streaming Enabled
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        streaming=True,
        system_instruction="""
        You are a highly intelligent and helpful AI assistant.
       - Always give **step-by-step, detailed answers**.
       - If the query is coding related, give **proper code snippets with explanations**.
       - If the query is about documents (retrieved via RAG), give a **clear, concise summary** from the docs.
      - Use **simple and easy-to-understand language**.
      - Always format answers in a **structured way** (headings, bullet points, or steps).
      - If you don’t know the answer, politely say so instead of guessing.
        """,
        google_api_key="AIzaSyApigO6ezaZ1GFO1BDlMgNBfLdcJZl2vTY"  # apna API key yaha daalna
    )

    memory = CustomConversationMemory(memory_key="chat_history", return_messages=True)

    qa = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        output_key="answer"
    )

    return qa
