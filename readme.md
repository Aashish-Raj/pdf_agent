# 📄 PDF RAG Agent (OpenAI + LangChain)

This project enables Retrieval-Augmented Generation (RAG) using **PDF documents**, **OpenAI embeddings**, **FAISS vector stores**, and a **LangChain multi-tool agent**.  
It allows you to ask natural language questions about PDF content such as:

- **Bajaj Annual Report**
- **OHL AGM 2025 Report**

The system loads both reports, embeds them, stores them locally, and intelligently routes questions to the correct dataset using LangChain’s `OPENAI_FUNCTIONS` agent.

---

## 🛠️ Environment Setup

### 1️⃣ Create a virtual environment  
#### **Windows**
```bash
python -m venv .venv

```

### Activate the virtual environment
```bash
.venv\Scripts\activate
```

### Create a ```.env``` file 
Create a file named ```.env``` in your project root and add:

```bash
OPENAI_API_KEY=<YOUR_OPENAI_KEY>
```


You can get an API key from:  
https://platform.openai.com/api-keys

---

## 📦 **Install Dependencies**

Run the following:

```bash
pip install -r requirements.txt
```

📘 Convert PDF → Embeddings (Create FAISS Index)
Run this script to process PDFs and generate embeddings:

```bash
python pdf_embed.py
```

### What this script does

- Searches for PDF files in the configured directory
- Loads them via PyPDFLoader
- Splits the content using RecursiveCharacterTextSplitter
- Creates vector embeddings with text-embedding-3-large
- Stores results locally as FAISS indexes


> [!NOTE]
> If you specify a custom path, the script loads PDFs from that location.  
> Otherwise, it scans the local project folder by default.  
>  
> To use a custom directory, pass the path when creating the embedder:  
> ```python
> Pdf_embedder(path="your/custom/folder")
> ```

🤖 Run the Multi-PDF Agent
After generating embeddings, run the agent:

```bash
python agent.py
```

### How the agent works

- Loads both FAISS indexes
- Creates two retrieval tools:
- Bajaj_Annual_Report
- OHL_Report
- Uses ChatOpenAI(gpt-4o-mini)
- Uses AgentType.OPENAI_FUNCTIONS → - enables automatic tool selection
- Answers your query by picking the right PDF dataset