# 🧠 RAG Router with LangGraph, AstraDB, Groq, HuggingFace — *Single File Project*

This project implements an **AI Router + RAG (Retrieval-Augmented Generation)** pipeline using **LangChain**, **LangGraph**, **AstraDB**, **Groq LLM**, and **HuggingFace embeddings** — all inside **one single `app.py` file**.

It automatically routes any user question to either:

* **AstraDB VectorStore (RAG)**
* **Wikipedia Search**

based on what the question is about.

Perfect for learning **RAG**, **vector search**, **LLM routing**, and **LangGraph workflows** in a simple way.

---

# 🚀 Features

### ✅ 1. Web Document Indexing

Automatically fetches and indexes these blogs:

* Agents in LLMs
* Prompt Engineering
* Adversarial Attacks on LLMs

### ✅ 2. HuggingFace Embeddings (No API Key Needed)

Uses:

```
all-MiniLM-L6-v2
```

Runs **locally**, no internet or HF token required.

### ✅ 3. AstraDB VectorStore

Stores vector embeddings in **Cassandra-backed vector DB**:

* Fast similarity search
* Fully serverless

### ✅ 4. Groq Router LLM

Uses:

```
Gemma2-9b-It
```

Router decides:

| Question Topic                   | Route       |
| -------------------------------- | ----------- |
| Agents, Prompt Engineering, LLMs | VectorStore |
| Anything else                    | Wikipedia   |

### ✅ 5. LangGraph Workflow

A graph-based state machine:

```
START → Route → (WikiSearch or Retrieve) → END
```

### ✅ 6. Fully Self-Contained

Everything is inside **one file**:

* No folders
* No modules
* No model files
* No notebooks

Just install dependencies and run.

---

# 📂 Project Structure

```
project/
│── app.py
│── requirements.txt
│── .env
│── README.md
```

---

# ⚙️ Installation

### 1. Clone the project / create a folder

```bash
git clone <your-repo>
cd project
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🔐 Environment Variables

Create a file named:

```
.env
```

Add the following:

```
ASTRA_DB_APPLICATION_TOKEN=your_astra_token
ASTRA_DB_ID=your_astra_db_id
GROQ_API_KEY=your_groq_api_key
```

⚠️ **HuggingFace API key NOT required**
The project uses a fully offline embedding model.

---

# ▶️ Run the Application

```bash
python app.py
```

The program will prompt you:

```
Ask a question:
```

Examples:

### Using RAG:

```
Ask a question: What is an agent in AI?
```

### Using Wikipedia:

```
Ask a question: Who is Virat Kohli?
```

---

# 🛠️ How It Works

### 1️⃣ Load and split documents

Fetched from Lilian Weng’s blog and chunked using `RecursiveCharacterTextSplitter`.

### 2️⃣ Convert documents to embeddings

Using HuggingFace MiniLM-L6-v2.

### 3️⃣ Store in AstraDB

Vectors stored in `qa_mini_demo` table.

### 4️⃣ Router LLM decides

Uses Groq Gemma2-9b to choose between:

* VectorStore
* Wikipedia

### 5️⃣ LangGraph executes workflow

And returns the final documents to user.

---

# 📦 Requirements

Provided in `requirements.txt`, includes:

* langchain
* langgraph
* cassio
* langchain-community
* langchain-groq
* langchain-huggingface
* wikipedia
* arxiv
* python-dotenv

---

# 📜 License

This project is free and open to use for learning or research.

---


