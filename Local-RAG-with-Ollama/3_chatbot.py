import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
import faiss
import ollama

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage


# ------------------------------------------------------------
# LOAD CONFIG
# ------------------------------------------------------------
load_dotenv()

FAISS_DB = os.getenv("FAISS_DB", "faiss_index.bin")
DATA_FILE = os.getenv("DATA_FILE", "data.txt")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1")
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")


# ------------------------------------------------------------
# LOAD CHUNKS
# ------------------------------------------------------------
def load_chunks():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = []
    chunk_size = 500

    for i in range(0, len(text), chunk_size):
        piece = text[i:i+chunk_size].strip()
        if piece:
            chunks.append(piece)

    return chunks


chunks = load_chunks()


# ------------------------------------------------------------
# EMBEDDING FUNCTION
# ------------------------------------------------------------
def embed(text: str):
    res = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(res["embedding"], dtype="float32")


# ------------------------------------------------------------
# FAISS INDEX LOADING
# ------------------------------------------------------------
index = faiss.read_index(FAISS_DB)


# ------------------------------------------------------------
# RETRIEVER TOOL
# ------------------------------------------------------------
@tool
def retrieve(query: str) -> str:
    """Retrieve relevant information using FAISS."""
    q_emb = embed(query).reshape(1, -1)
    D, I = index.search(q_emb, k=3)

    result = ""
    for idx in I[0]:
        result += f"Source: LOCAL_TEXT_FILE\nContent: {chunks[idx]}\n\n"

    return result


# ------------------------------------------------------------
# AGENT SETTINGS
# ------------------------------------------------------------
llm = init_chat_model(
    CHAT_MODEL,
    model_provider=MODEL_PROVIDER,
    temperature=0
)

prompt = PromptTemplate.from_template("""
You are a helpful assistant. You will be provided with a query and a chat history.
Your task is to retrieve relevant information from the vector store using the 'retrieve' tool.

Query:
{input}

Chat History:
{chat_history}

If you don't know the answer, say "I don't know".

Use this format:
<ANSWER>
Source: source_url

Scratchpad:
{agent_scratchpad}
""")

tools = [retrieve]

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


# ------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------
st.set_page_config(page_title="FAISS Agentic RAG", page_icon="🧠")
st.title("🧠 FAISS-Powered Agentic RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []


# DISPLAY HISTORY
for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)


user_input = st.chat_input("Ask me anything...")

if user_input:

    # UI: show user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append(HumanMessage(user_input))

    # RUN RAG AGENT
    result = agent_executor.invoke({
        "input": user_input,
        "chat_history": st.session_state.messages
    })

    output = result["output"]

    # UI: show assistant message
    with st.chat_message("assistant"):
        st.markdown(output)
    st.session_state.messages.append(AIMessage(output))
