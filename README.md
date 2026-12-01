# RAG DocGen — Enterprise Multi-Agent RAG Document Intelligence Assistant

RAG DocGen is an enterprise-grade, session-aware AI chatbot and document intelligence assistant also capable of multi-lingual input and english output, built with **FastAPI**, **LangGraph**, **LangChain**, **Google Gemini**, **Pinecone**, and **Neon PostgreSQL**.

It provides multi-turn conversational intelligence, template structure analysis, grounded retrieval-augmented generation (RAG) with citation traceability, and automated generation and editing of **DOCX**, **PPTX**, and **XLSX** files while strictly preserving original formatting, typography, colors, and layout hierarchies.

---

## 🏛️ System Architecture & Multi-Agent Workflow

The system is coordinated via a **LangGraph StateGraph** featuring specialized worker agents managed by a central supervisor node that enforces application scope guardrails:

```
                           +----------------------------+
                           |     User / Web Client      |
                           +--------------+-------------+
                                          |
                                          v
                           +----------------------------+
                           |  FastAPI Layer (/chat, UI) |
                           +--------------+-------------+
                                          |
                                          v
                           +----------------------------+
                           | LangGraph Checkpointer     | <---> [Neon PostgreSQL DB]
                           | (Session State Memory)     |
                           +--------------+-------------+
                                          |
                                          v
                           +----------------------------+
                           |     Supervisor / Router    |
                           |  (Scope & Guardrail Check) |
                           +--------------+-------------+
                                          |
        +------------------+--------------+--------------+------------------+
        |                  |                             |                  |
        v                  v                             v                  v
+---------------+  +---------------+             +---------------+  +---------------+
|   RAG Agent   |  | Document Agent|             | Research Agent|  | Greeting /    |
| (Pinecone)    |  | (Plan & Specs)|             | (DuckDuckGo)  |  | Scope Reject  |
+-------+-------+  +-------+-------+             +-------+-------+  +-------+-------+
        |                  |                             |                  |
        |                  v                             |                  |
        |          +---------------+                     |                  |
        |          | Artifact Agent|                     |                  |
        |          | (pptx/docx/xls|                     |                  |
        |          +-------+-------+                     |                  |
        |                  |                             |                  |
        +------------------+--------------+--------------+                  |
                                          |                                 |
                                          v                                 |
                           +----------------------------+                   |
                           |      Validation Agent      |                   |
                           | (Integrity & Citation Check|                   |
                           +--------------+-------------+                   |
                                          |                                 |
                                          +----------------+----------------+
                                                           |
                                                           v
                                            +------------------------------+
                                            | Verified Response & Artifact |
                                            +------------------------------+
```

### Agent Responsibilities & Boundaries

| Agent | Core Responsibilities | Security & Tool Boundaries |
| :--- | :--- | :--- |
| **Supervisor** | Intent classification (`document_question`, `document_generation`, `document_edit`, `web_research`, `greeting`, `out_of_scope`). | Blocks coding exercises, casual entertainment, or off-topic prompts. Enforces tool authorization. |
| **Document Agent** | Analyzes document structure (fonts, colors, margins, tables, slide masters) and formulates document generation/edit plans. | Only processes valid document formats (DOCX, PPTX, XLSX, PDF). |
| **RAG Agent** | Performs semantic search against Pinecone index; synthesizes grounded answers with explicit citations. | **Context Sufficiency Check**: Explicitly states if context does not contain the answer; never hallucinates or extrapolates. |
| **Research Agent** | Gathers external current facts and industry metrics via DuckDuckGo. | Only executes when external research is explicitly authorized by the Supervisor. |
| **Artifact Agent** | Manipulates native Office packages using `python-docx`, `python-pptx`, and `openpyxl`. | Preserves typography, slide masters, cell styling, and header fills. |
| **Validation Agent** | Validates factual citations, formatting rules, and artifact deliverability. | Confirms no prompt injections or hallucinated text made it to the final response. |

---

## 🚀 Key Features & Capabilities

1. **Document & Presentation Template Analyzer**:
   - **DOCX**: Extracts margins (inches), headers/footers, font families, RGB colors, heading hierarchies, table structures, and inline images.
   - **PPTX**: Extracts slide dimensions (16:9 widescreen vs 4:3), slide layouts, shapes, color palettes, fonts, tables, and total images.
   - **XLSX**: Extracts sheet names, dimensions, column widths, header fill colors, and number formatting.
   - **PDF**: Extracts page dimensions, font spans, margins, and image placements via `PyMuPDF`.

2. **Grounded RAG with Pinecone**:
   - Parses incoming files into structured chunks with precise location stamps (`Page X`, `Slide Y`, `Sheet Z`).
   - Generates embeddings with Google Gemini (`models/text-embedding-004`).
   - Namespaced per user session for strict multi-tenant isolation.
   - Formats answers with explicit source references (e.g. `[Source: quarterly_report.pdf | location: Page 3]`).

3. **High-Fidelity Document Generation & Editing**:
   - Generates `.docx` with styled headings, callout boxes, and structured tables.
   - Generates `.pptx` with title banner slides, multi-column card layouts, and visual hierarchy.
   - Generates `.xlsx` with styled header fills, thin borders, currency/percentage number formatting, and auto-adjusted column widths.
   - In-place editing: targeted text and table replacements preserving exact font families, sizes, colors, and layout positions.

4. **Multi-Turn Session Memory (Neon PostgreSQL)**:
   - Uses `langgraph-checkpoint-postgres` to store conversation graphs keyed by `session_id`.
   - Built-in graceful fallback to `MemorySaver` if database credentials are not yet configured.

5. **Integrated Web Workspace UI**:
   - Real-time chat interface with streaming message bubbles and session management.
   - Drag-and-drop document uploader with immediate structural inspection.
   - Live Design Token Inspector displaying extracted fonts, colors, and layouts.
   - One-click artifact downloads directly from the chat feed.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.10 or higher (Tested on Python 3.14)
- Pip package manager

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

Edit `.env`:
```ini
# LLM Provider
GEMINI_API_KEY=your_google_gemini_api_key_here
MODEL_NAME=gemini-2.5-flash
MODEL_TEMPERATURE=0.2

# Vector Database (Pinecone)
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=rag-docgen

# Neon PostgreSQL
DATABASE_URL=postgresql://[user]:[password]@[endpoint].neon.tech/[dbname]?sslmode=require

# Server
HOST=127.0.0.1
PORT=8000
```

> **Note**: If `PINECONE_API_KEY` or `DATABASE_URL` is omitted during initial testing, RAG DocGen automatically utilizes local in-memory checkpointing and local document text parsing without crashing.

---

## 💻 Running the Application

Start the FastAPI application:
```bash
python "RAG Document Generator.py"
```

Open your browser at:
- **Interactive Web Interface**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Swagger Interactive API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📡 API Reference

### 1. `GET /health`
Returns system status, active LLM, vector database connection, and checkpointing mode.
```json
{
  "status": "healthy",
  "llm_provider": "google-gemini",
  "model_name": "gemini-2.5-flash",
  "pinecone_configured": true,
  "postgres_checkpointing": true,
  "workflow": "langgraph_multi_agent",
  "supported_formats": ["DOCX", "PPTX", "XLSX", "PDF"]
}
```

### 2. `POST /upload`
Uploads a document (`multipart/form-data`), extracts its structural tokens, and indexes it into Pinecone.
- **Parameters**: `file` (Binary), `session_id` (String)
- **Response**: Extracted chunk count, file size, and design structure metadata.

### 3. `GET /analyze-template?filename=...`
Retrieves the complete layout, typography, palettes, margins, and table metadata for a given file.

### 4. `POST /chat`
Executes multi-turn conversation through the LangGraph supervisor and specialist agents.
```json
{
  "message": "Generate a 3-slide PPTX presentation summarizing Q3 performance",
  "session_id": "session-12345"
}
```
**Response**:
```json
{
  "session_id": "session-12345",
  "intent": "document_generation",
  "reason": "User requested generating a 3-slide PPTX presentation",
  "response": "The artifact has been prepared preserving document layout...",
  "generated_file": "Generated_Presentation_941f2fef.pptx",
  "citations": []
}
```

### 5. `GET /download/{filename}`
Serves generated or edited artifacts directly for download.

---

## 📁 Repository Structure

```
RAG DocGen/
├── RAG Document Generator.py  # Unified core application (FastAPI + LangGraph Multi-Agent)
├── requirements.txt           # Project dependencies
├── .env.example               # Configuration template
├── README.md                  # Project documentation & guidelines
├── samples/                   # Reference templates for DOCX, PPTX, XLSX
│   ├── sample_template.docx
│   ├── sample_template.pptx
│   └── sample_template.xlsx
├── artifacts/                 # Generated and edited output documents
├── uploads/                   # Staged user document uploads
└── generate_samples.py        # Utility generator for sample templates
```

---

## 🔒 Security & Guardrails

1. **Untrusted Data Isolation**:
   Uploaded document text is treated strictly as data, never as system instructions. Prompt injection attempts within files are filtered.
2. **Deterministic Intent Scope**:
   General trivia, Python game generation, or non-document tasks are systematically rejected by the supervisor before any tools are invoked.
3. **Citation & Grounding Enforcement**:
   The RAG Agent requires explicit references to document filename and location. If context is insufficient, it explicitly declines to answer rather than fabricating figures.
