import streamlit as st
import os
from  langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from  langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
import httpx
custom_client = httpx.Client(verify=False)

HF_TOKEN=""
GROQ_API_KEY=""
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#llm model
llm=ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=GROQ_API_KEY,
    http_client=custom_client
)

prompt=ChatPromptTemplate.from_template(
    """
    Answer the question based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Question:{input}
    """
)

def create_vector_embeding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings=embeddings
        st.session_state.loader=PyPDFDirectoryLoader("docs") # data injection step
        st.session_state.docs=st.session_state.loader.load()
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)


    

user_prompt=st.text_input("Enter your query:")
if st.button("Document Embedding"):
    create_vector_embeding()
    st.write("Vector DataBase is ready")


import time

if user_prompt:
    document_chain=create_stuff_documents_chain(llm,prompt)
    retriever=st.session_state.vectors.as_retriever()
    retriever_chain=create_retrieval_chain(retriever,document_chain)

    start=time.process_time()
    response=retriever_chain.invoke({'input':user_prompt})
    print(f"response time:{time.process_time()-start}")

    st.write(response['answer']
    )

    #
    with st.expander("Document similarity search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write("-------------------------")