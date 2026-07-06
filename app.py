import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Cargar variables de entorno (para desarrollo local)
load_dotenv()

# Configuración de la página web
st.set_page_config(page_title="Mi Asistente RAG", page_icon="🤖")
st.title("🤖 Chatea con el Proyecto Delta")
st.write("Introduce tu pregunta sobre el documento de especificaciones técnicas.")

# Inicializar el pipeline de IA (usamos cache para que no se recargue en cada clic)
@st.cache_resource
def inicializar_rag():
    loader = TextLoader("mi_documento.txt", encoding="utf-8")
    documento = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    trozos = text_splitter.split_documents(documento)
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(trozos, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 2})

try:
    retriever = inicializar_rag()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    system_prompt = (
        "Eres un asistente experto. Responde usando únicamente el contexto.\n\n"
        "Contexto:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    chain_documentos = create_stuff_documents_chain(llm, prompt)
    cadena_rag = create_retrieval_chain(retriever, chain_documentos)

    # Interfaz de usuario de Streamlit
    pregunta = st.text_input("¿Qué deseas saber del documento?", placeholder="Ej: ¿Cómo se despliega el módulo?")

    if pregunta:
        with st.spinner("Pensando..."):
            resultado = cadena_rag.invoke({"input": pregunta})
            st.subheader("✨ Respuesta:")
            st.write(resultado["answer"])

except Exception as e:
    st.error(f"Configura tu OPENAI_API_KEY para arrancar la app. Error: {e}")