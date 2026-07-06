import os
from dotenv import load_dotenv

# Esto carga automáticamente la clave del archivo .env
load_dotenv()

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Carga la API Key desde el archivo .env
load_dotenv()

print("🤖 Iniciando el pipeline RAG...")

# 1. Cargar el documento de texto local
loader = TextLoader("mi_documento.txt", encoding="utf-8")
documento = loader.load()

# 2. Trocear el texto (Chunking)
text_splitter = RecursiveCharacterCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
trozos = text_splitter.split_documents(documento)
print(f"📄 Documento fragmentado en {len(trozos)} trozos.")

# 3. Convertir trozos a Vectores y guardarlos en Chroma (en memoria)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = Chroma.from_documents(trozos, embeddings)
print("📦 Vectores generados y guardados en la base de datos.")

# 4. Configurar el recuperador (Retriever) y el LLM
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 5. Definir el comportamiento de la IA (Prompt)
system_prompt = (
    "Eres un asistente experto y preciso. Responde a la pregunta del usuario "
    "utilizando únicamente el siguiente contexto proporcionado. Si encuentras la respuesta, "
    "documéntala brevemente. Si no está en el contexto, di textualmente: "
    "'No encuentro esa información en el documento'.\n\n"
    "Contexto:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 6. Ensamblar la cadena de ejecución (Chain)
chain_documentos = create_stuff_documents_chain(llm, prompt)
cadena_rag = create_retrieval_chain(retriever, chain_documentos)

# 7. Ejecutar la consulta de prueba
pregunta = "¿Cuál es el procedimiento exacto para desplegar el módulo de integración?"
print(f"\n❓ Preguntando: {pregunta}")

resultado = cadena_rag.invoke({"input": pregunta})

print("\n✨ Respuesta de la IA:")
print(resultado["answer"])