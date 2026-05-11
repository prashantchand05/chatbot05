import pdfplumber
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate



OPENAI_API_KEY = 


st.header("My First Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload your documents here and start asking questions ", type=["pdf", "docx", "txt"])

#Extract contents from the PDF and chunk it 
if file is not None:
    # Extract text from the PDF file
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    st.write(text)

    #Split text into chunks 
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = text_splitter.split_text(text)
#st.write(chunks)

#generating Embeddings 

embeddings = OpenAIEmbeddings(
    model = "text-embedding-3-small",
    openai_api_key = OPENAI_API_KEY
)

#storing the embeddings in vector database
vector_Store = FAISS.from_texts(chunks,embeddings)

#get user question 
user_question = st.text_input("Ask your question here") 

#generate answer 
# question -> embeddings -> similarity search -> results to LLM -> response (CHAIN)

retriever = vector_store.as_retriever(
    search_type="mmr",      #basically a search technique 
    search_kwargs={"k":4}   #it helps to find me the best closest 4 chunks to the question 
)

#define the LLM and Prompts 
llm = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature= 0.3, #it controls the randomness of the output 
    max_tokens = 1000, #it controls the length of the output
    openai_api_key = OPENAI_API_KEY
)

#provide the prompt 
prompt =  ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant answering questions about a PDF documents.\n\n"
     "Guidelines:\n"
     "1.Provide complete well-explained answers using the retrieved chunks from the document.\n"
     "2. If you don't know the answer, say you don't know. Don't try to make up an answer.\n"
     "3. Always use all the relevant chunks provided to you to answer the question.\n"
     "4. If the question is not related to the document, politely inform the user that you can only answer questions related to the document.\n"
     "5. Be concise and provide accurate information.\n\n"
     "Context:\n{context}"),
     ("human", "{question}")
])



chain = {
    {"context": retriever | format_docs, "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()

}


if user_question:
    response = chain.invoke(user_question)
    st.write(response)






