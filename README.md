
# Cognivault – Enterprise Agentic RAG System

An enterprise-grade **Agentic Retrieval-Augmented Generation (RAG)** system built with LangGraph, Portkey LLM Gateway, Gemini Embeddings, and Zilliz Cloud. Cognivault intelligently retrieves relevant information from enterprise documents while distinguishing trusted technical knowledge (**True Data**) from irrelevant or noisy information (**Noisy Data**).

The system combines history-aware planning, semantic retrieval, reranking, and safety guardrails to deliver accurate, context-aware, and reliable responses.

## 🚀 Key Features

- **Agentic Intelligence:** LangGraph-powered workflow for multi-step reasoning, intelligent planning, retrieval, and conversation-aware responses.
- **Input & Output Guardrails:** NVIDIA NeMo Guardrails integration to help detect off-topic queries, prompt injection, jailbreak attempts, and unsafe responses.
- **LLM Gateway:** Portkey integration for centralized LLM routing, automatic fallback between primary and backup models, retries, and response caching.
- **Enterprise Vector Search:** Zilliz Cloud (Milvus) for scalable vector storage and similarity-based document retrieval.
- **Gemini Embeddings:** Google `gemini-embedding-2-preview` for generating 3072-dimensional document and query embeddings.
- **Semantic Reranking:** FlashRank for improving retrieval relevance by reranking the initially retrieved document chunks.
- **Document Processing:** Local parsing of PDF, HTML, TXT, DOCX, and PPTX files without relying on external OCR services.
- **Conversation Awareness:** History-aware query planning to understand follow-up questions and maintain conversational context.
- **Observability:** Pydantic Logfire and LangSmith for tracing, debugging, and monitoring agent workflows.
- **Evaluation Pipeline:** RAGAS-based evaluation suite with six evaluation metrics and a dedicated Streamlit demonstration interface.

## 🏗️ Architecture

```text
                User Query
                     |
                     v
             NeMo Guardrails
              Input Validation
                     |
                     v
              LangGraph Workflow
                     |
                     v
               Planner Agent
                     |
          +----------+----------+
          |                     |
          v                     v
   Conversational         Knowledge Retrieval
      Response                   |
                                v
                       Gemini Embeddings
                                |
                                v
                       Zilliz Cloud Search
                                |
                                v
                       FlashRank Reranker
                                |
                                v
                         Context Builder
                                |
                                v
                         Portkey Gateway
                                |
                         Primary / Fallback
                                |
                                v
                         Response Generator
                                |
                                v
                         Output Guardrails
                                |
                                v
                           Final Answer
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Orchestration | LangGraph, LangChain |
| LLM Gateway | Portkey |
| LLM Providers | Groq |
| Embeddings | Google Gemini Embeddings |
| Vector Database | Zilliz Cloud (Milvus) |
| Reranking | FlashRank |
| Guardrails | NVIDIA NeMo Guardrails |
| Document Parsing | PyPDF, pdfplumber, BeautifulSoup, python-docx, python-pptx |
| Backend | FastAPI |
| Frontend | Streamlit |
| Observability | Pydantic Logfire, LangSmith |
| Evaluation | RAGAS |
| Environment Management | uv, python-dotenv |

## 📂 Project Structure

```text
Cognivault/
│
├── app/
│   ├── agents/
│   │   ├── state.py
│   │   ├── planner.py
│   │   ├── retriever.py
│   │   └── responder.py
│   │
│   ├── gateway/
│   │   └── client.py
│   │
│   ├── services/
│   │   ├── ingestion/
│   │   └── retrieval/
│   │
│   ├── guardrails/
│   ├── evaluation/
│   ├── config.py
│   └── main.py
│
├── DATA/
│   ├── true_data/
│   └── noisy_data/
│
├── tests/
├── streamlit_app/
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

*Note: Update the structure above as your implementation evolves.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Zafar-Ashkaf/Cognivault.git
cd Cognivault
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
# Gemini Embeddings
GEMINI_API_KEY=

# Zilliz Cloud
ZILLIZ_CLOUD_URI=
ZILLIZ_CLOUD_TOKEN=
ZILLIZ_COLLECTION=cognivault

# Portkey Gateway
PORTKEY_API_KEY=
GROQ_SLUG=rag
GROQ_SLUG_2=brag

# Groq (if direct provider access is used)
GROQ_API_KEY=
GROQ_FALLBACK_API_KEY=

# LangSmith
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=cognivault
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Never commit your actual `.env` file or API keys to GitHub.

### 4. Run the Application

```bash
uv run streamlit run streamlit_app/app.py
```

*Adjust the entry-point path if your Streamlit application uses a different filename.*

## 🔍 How Cognivault Works

1. **Query Validation:** NeMo Guardrails validates incoming queries before they enter the retrieval workflow.
2. **Intent Planning:** The Planner Agent analyzes the user's query and conversation history.
3. **Query Processing:** The system determines whether the request needs a conversational response or knowledge retrieval.
4. **Vector Retrieval:** Gemini generates query embeddings, and Zilliz retrieves relevant document chunks.
5. **Semantic Reranking:** FlashRank reranks retrieved chunks to prioritize the most relevant context.
6. **Response Generation:** Portkey routes the LLM request to the configured primary or fallback model.
7. **Output Validation:** Guardrails help validate the generated response before returning it.
8. **Observability:** Logfire and LangSmith capture workflow traces for debugging and evaluation.

## 📊 Evaluation

Cognivault includes a RAGAS-based evaluation pipeline designed to assess retrieval and generation quality using six metrics.

The evaluation suite is intended to measure:

- Context Precision
- Context Recall
- Faithfulness
- Answer Relevancy
- Answer Correctness
- Context Relevancy

## 🔐 Security & Reliability

- API keys managed through environment variables.
- Input and output validation using guardrails.
- Configurable LLM fallback routing through Portkey.
- Retry handling for transient API failures.
- Separation of trusted and noisy document sources.
- Tracing and monitoring for workflow debugging.

## 🎯 Project Goals

Cognivault aims to demonstrate practical enterprise GenAI engineering concepts:

- Agentic RAG architecture using LangGraph.
- Scalable vector retrieval using Zilliz Cloud.
- Context-aware multi-step query planning.
- Semantic reranking for improved retrieval quality.
- Centralized LLM gateway and fallback management.
- Document ingestion and preprocessing pipelines.
- Responsible AI practices through guardrails.
- Evaluation and observability for RAG applications.

## 👨‍💻 Author

**Md Ashfak Alam**

https://github.com/Zafar-Ashfak/Cognivault

---

⭐ If you find Cognivault interesting, consider giving the repository a star!
