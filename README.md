# FinBase Customer Support Assistant

An AI-powered customer support assistant that answers FinBase customer questions using information retrieved from financial policy documents.

The application uses **Retrieval-Augmented Generation (RAG)**, hybrid search, and Google Gemini to generate context-based answers with supporting document references.

## Project Overview

Customers can ask questions about FinBase financial products and services, including:

- Savings Accounts
- Credit Cards
- Personal Loans
- Fixed Deposits
- Payments, UPI and Refunds
- KYC and Security Policies

The assistant retrieves relevant information from the provided policy documents and uses Google Gemini to generate customer-friendly responses.

When the required information is unavailable in the documents, the assistant is designed to abstain instead of inventing an answer.

## Key Features

- PDF document extraction and text preprocessing.
- Text chunking with overlapping content.
- Semantic search using Sentence Transformers.
- Keyword-based retrieval using BM25.
- Hybrid retrieval combining semantic and keyword search.
- Reciprocal Rank Fusion for combining search results.
- Google Gemini integration for answer generation.
- Source references with document names and page numbers.
- Conversation history using Streamlit session state.
- Clear conversation functionality.
- Abstention when supporting information is unavailable.
- Retrieval and answer evaluation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| User Interface | Streamlit |
| PDF Processing | pypdf |
| Data Processing | Pandas, NumPy |
| Text Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Search | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Large Language Model | Google Gemini |
| Environment Variables | python-dotenv |
| Evaluation | scikit-learn |

## Project Architecture

```text
                  Customer Question
                         |
                         v
                 Streamlit Interface
                         |
                         v
                Hybrid Retrieval System
                    /          \
                   /            \
                  v              v
             BM25 Search    Semantic Search
                  \              /
                   \            /
                    v          v
                 Result Fusion
                       |
                       v
              Relevant Document Chunks
                       |
                       v
                 Google Gemini
                       |
                       v
                Generated Answer
                       |
                       v
              Answer with Citations
                       |
                       v
                Streamlit Interface
```

## Document Processing Pipeline

The application processes six FinBase PDF policy documents through the following stages:

1. **PDF Extraction:** Extract text from source PDF documents.
2. **Preprocessing:** Clean and normalize extracted text.
3. **Chunking:** Divide documents into smaller overlapping text chunks.
4. **Embedding Generation:** Convert chunks into numerical vector representations.
5. **Vector Storage:** Store embeddings and document metadata in ChromaDB.
6. **Retrieval:** Retrieve relevant content using BM25 and semantic search.
7. **Answer Generation:** Provide retrieved context to Google Gemini.
8. **Source Attribution:** Display supporting document names and page numbers.

## Project Structure

```text
finbase-customer-support-assistant/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- data/
|   |-- raw/                 # Source PDFs supplied locally
|   |-- processed/           # Generated processing files
|
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retrieval.py
|   |-- hybrid_retrieval.py
|   |-- llm.py
|   |-- response_generator.py
|
|-- evaluation/
|   |-- test_dataset.py
|   |-- test_questions.json
|   |-- evaluate.py
|   |-- evaluate_retrieval.py
|   |-- evaluate_answers.py
|
|-- vector_db/               # Generated local vector database
```

**Note:** The `data/raw/` PDF documents, processed files, and vector database are excluded from GitHub. Users must supply their own authorized source PDF documents before preparing the knowledge base. Generated files are created locally when the processing pipeline runs.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/22P61A0533/finbase-customer-support-assistant.git
cd finbase-customer-support-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add source PDF documents

Create the following folder if it does not exist:

```text
data/raw/
```

Place your authorized FinBase policy PDF documents inside this folder.

The application requires the source documents to build its knowledge base.

### 5. Configure Google Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your own API key.

**Security:** Never upload `.env` or expose your API key publicly.

### 6. Prepare the knowledge base

Run the document-processing modules in this order:

```bash
python -m src.data_loader
python -m src.preprocessing
python -m src.chunking
python -m src.embeddings
python -m src.vector_store
```

These steps extract, clean, chunk, embed, and store the policy documents.

### 7. Start the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Evaluation

The answer evaluation uses a test dataset containing 10 questions.

| Metric | Result |
|---|---:|
| Total Test Questions | 10 |
| Answerable Questions Passed | 9 |
| Unsupported Questions Passed | 1 |
| Answerable Accuracy | 100% |
| Abstention Accuracy | 100% |
| Keyword Coverage | 100% |
| Citation Availability (Answerable Questions) | 100% |
| Overall Success Rate | 100% |

**Evaluation note:** These results represent performance on the current 10-question test dataset only. They do not guarantee 100% accuracy for all possible customer questions.

Run answer evaluation:

```bash
python -m evaluation.evaluate_answers
```

Run retrieval evaluation:

```bash
python -m evaluation.evaluate_retrieval
```

## Limitations

- Responses are limited to information available in the provided policy documents.
- The quality of answers depends on document coverage and retrieval quality.
- Google Gemini API access and internet connectivity are required for answer generation.
- Evaluation results are based on a limited test dataset.
- The assistant does not replace official financial advice or customer support verification.
- Source PDF documents must be supplied locally and are not included in the public repository.

## Future Improvements

- Expand the evaluation dataset.
- Improve retrieval performance using additional test cases.
- Add more financial policy documents.
- Improve conversation management.
- Deploy the application using Streamlit Community Cloud.
- Add automated testing and monitoring.

## Security

- API credentials are stored in environment variables.
- `.env` is excluded through `.gitignore`.
- Source PDFs, generated databases, and intermediate files are excluded from Git.

## Author

Developed as a Python-based AI customer support project demonstrating document processing, hybrid information retrieval, Retrieval-Augmented Generation, and LLM integration.
