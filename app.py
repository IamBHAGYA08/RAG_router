###############################################
# app.py — Single file complete RAG + Router
###############################################

import os
from dotenv import load_dotenv

# Install: pip install -r requirements.txt

###############################################
# Load ENV Vars
###############################################
load_dotenv()

ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_ID = os.getenv("ASTRA_DB_ID")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

###############################################
# Imports
###############################################

import cassio
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Astra Vector Store
from langchain.vectorstores.cassandra import Cassandra

# Router LLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_groq import ChatGroq

# External Tools
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun

# LangGraph
from typing_extensions import TypedDict
from typing import List
from langgraph.graph import START, END, StateGraph

from langchain.schema import Document


###############################################
# STEP 1 — Init Astra DB
###############################################

cassio.init(
    token=ASTRA_DB_APPLICATION_TOKEN,
    database_id=ASTRA_DB_ID
)

###############################################
# STEP 2 — Load Web Docs & Split
###############################################

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [doc for sub in docs for doc in sub]

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=500, chunk_overlap=0
)
splits = splitter.split_documents(docs_list)

###############################################
# STEP 3 — Embeddings & Cassandra VectorStore
###############################################

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Cassandra(
    embedding=embeddings,
    table_name="qa_mini_demo",
    session=None,
    keyspace=None
)

vector_store.add_documents(splits)
retriever = vector_store.as_retriever()

print(f"[+] Inserted {len(splits)} chunks into AstraDB")


###############################################
# STEP 4 — Router LLM (Groq)
###############################################

class RouteQuery(BaseModel):
    datasource: Field(
        default="vectorstore",
        description="Choose between wikipedia or vectorstore",
        regex="^(vectorstore|wiki_search)$"
    )

llm_router = ChatGroq(
    model_name="Gemma2-9b-It",
    groq_api_key=GROQ_API_KEY
).with_structured_output(RouteQuery)

router_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You route questions:
- If question is about agents, LLMs, adversarial attacks → vectorstore
- Otherwise → wikipedia search"""
    ),
    ("human", "{question}")
])

def route_question(question):
    return (router_prompt | llm_router).invoke({"question": question})


###############################################
# STEP 5 — Wikipedia + Arxiv Tools
###############################################

wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

arxiv = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

###############################################
# STEP 6 — LangGraph State Machine
###############################################

class GraphState(TypedDict):
    question: str
    documents: List[str]


def retrieve_node(state):
    question = state["question"]
    docs = retriever.invoke(question)
    return {"question": question, "documents": docs}


def wiki_search_node(state):
    question = state["question"]
    result = wiki.invoke({"query": question})
    result_doc = Document(page_content=str(result))
    return {"question": question, "documents": [result_doc]}


def route_node(state):
    question = state["question"]
    result = route_question(question)
    return result.datasource


workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("wiki_search", wiki_search_node)

workflow.add_conditional_edges(
    START,
    route_node,
    {
        "vectorstore": "retrieve",
        "wiki_search": "wiki_search"
    }
)

workflow.add_edge("retrieve", END)
workflow.add_edge("wiki_search", END)

app = workflow.compile()


###############################################
# STEP 7 — Run RAG Router
###############################################

if __name__ == "__main__":
    print("\n=== RAG Router Example ===\n")
    question = input("Ask a question: ")

    for event in app.stream({"question": question}):
        print(event)

    print("\n=== Completed ===")
