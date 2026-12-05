# Extractive RAG – Hybrid Search, Reranking & Verbatim Answers

## 1. Project Overview

This project implements an **Extractive Retrieval-Augmented Generation (RAG)** system that retrieves accurate information directly from PDF documents.

It combines:
- PDF text and table extraction.
- Sentence-based document chunking.
- Dense retrieval using FAISS and Ollama embeddings.
- Sparse retrieval using BM25.
- Hybrid search using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- LLM-based sentence selection.
- Verbatim answers with original PDF page numbers.

Unlike traditional generative RAG systems, this implementation does not allow the LLM to generate answers. Instead, the LLM selects relevant sentences from the retrieved document, and the application displays the original text.

**Main Objective:** Provide document-grounded answers while preserving the original wording and page references.

---

## 2. Key Features

| Feature | Description |
|---|---|
| PDF Extraction | Extracts text, headings, code blocks and tables using PyMuPDF. |
| Sentence Extraction | Splits extracted content into individual sentences. |
| Page Tracking | Maintains the original PDF page number for each sentence. |
| Smart Chunking | Creates overlapping sentence-based chunks without crossing sections. |
| Dense Retrieval | Uses Ollama embeddings and FAISS for semantic search. |
| Sparse Retrieval | Uses BM25 for keyword-based search. |
| Hybrid Search | Combines dense and sparse search results using RRF. |
| Reranking | Uses a CrossEncoder to rank the most relevant chunks. |
| Sentence Selection | Uses Qwen3 LLM with structured output to select relevant sentences. |
| Verbatim Answers | Returns original document sentences without LLM-generated content. |
| Heading Matching | Identifies questions that directly reference chapter or section headings. |

---

## 3. System Architecture

```text
                  PDF DOCUMENT
                       |
                       v
              PyMuPDF Extraction
                       |
             +---------+---------+
             |                   |
             v                   v
         Text Extract        Table Extract
             |                   |
             +---------+---------+
                       |
                       v
                Heading Detection
                       |
                       v
                Sentence Splitting
                       |
                       v
               Sentence Metadata
            (Text, Page, Chapter,
                  Section)
                       |
                       v
                Chunk Creation
              (5 Sentences,
               2 Overlap)
                       |
             +---------+---------+
             |                   |
             v                   v
        Dense Retrieval     Sparse Retrieval
        Ollama Embedding       BM25
             |                   |
             v                   v
            FAISS             BM25 Index
             |                   |
             +---------+---------+
                       |
                       v
               Hybrid Search
              (RRF Algorithm)
                       |
                       v
                CrossEncoder
                  Reranking
                       |
                       v
                Top-K Chunks
                       |
                       v
             Extract Sentence IDs
                       |
                       v
                 Qwen3 LLM
              Structured Output
                       |
                       v
              Sentence Selection
                       |
                       v
              Original Sentences
                       |
                       v
              VERBATIM ANSWER
                 + PAGE NUMBER
```

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyMuPDF | PDF text and table extraction |
| Pandas | Chunk data export and processing |
| NumPy | Numerical operations |
| FAISS | Vector similarity search |
| Ollama | Local LLM and embedding execution |
| Qwen3 4B | Relevant sentence selection |
| Qwen3 Embedding 0.6B | Document and query embeddings |
| BM25 | Keyword-based retrieval |
| Sentence Transformers | Cross-encoder reranking |
| BGE Reranker Base | Relevance scoring |
| Pydantic | Structured LLM output validation |

---

## 5. Project Requirements

### Prerequisites

- Python 3.10 or later.
- Ollama installed.
- PDF document available locally.
- Sufficient RAM to load the embedding and reranking models.

### Install Python Dependencies

```bash
pip install pymupdf faiss-cpu numpy rank-bm25 sentence-transformers langchain-ollama pydantic pandas
```

### Install Ollama Models

Pull the Qwen3 language model:

```bash
ollama pull qwen3:4b
```

Pull the embedding model:

```bash
ollama pull qwen3-embedding:0.6b
```

Start Ollama:

```bash
ollama serve
```

If Ollama is already running as a background service, you do not need to start another instance.

---

## 6. Project Configuration

Update the PDF file path in the Python script:

```python
FILE_PATH = "AI_ML_Fundamentals_RAG_Knowledge_Guide.pdf"
```

### Important Parameters

| Parameter | Default | Description |
|---|---:|---|
| CHUNK_SENTENCES | 5 | Number of sentences per chunk |
| CHUNK_OVERLAP | 2 | Number of overlapping sentences |
| FETCH_K | 20 | Candidate chunks retrieved from hybrid search |
| TOP_K | 4 | Maximum chunks retained after reranking |
| MIN_RERANK_SCORE | 0.05 | Minimum accepted reranking score |
| NOT_FOUND | Text | Message displayed when no answer is found |

These parameters can be adjusted depending on the document and retrieval performance.

---

## 7. Execution Workflow

### Step 1: PDF Extraction

The `load_sentences()` function extracts:
- Text content.
- Tables and their rows.
- Chapter headings.
- Section headings.
- Code blocks.
- Original page numbers.

Repeated page headers and footers are filtered.

### Step 2: Sentence Chunking

The `make_chunks()` function groups sentences into overlapping chunks.

Example:

```text
Chunk 1: Sentence 1, 2, 3, 4, 5
Chunk 2: Sentence 4, 5, 6, 7, 8
Chunk 3: Sentence 7, 8, 9, 10, 11
```

This preserves context between neighbouring chunks.

The generated chunks are also exported to:

```text
chunks.csv
```

### Step 3: Dense Retrieval

The document chunks are converted into embeddings using:

```python
OllamaEmbeddings(model="qwen3-embedding:0.6b")
```

FAISS stores normalized vectors and retrieves semantically similar chunks using cosine similarity.

### Step 4: Sparse Retrieval

BM25 searches for keyword matches between the user question and document chunks.

This helps retrieve information containing exact technical terms, keywords and phrases.

### Step 5: Hybrid Search

Dense and sparse search results are combined using Reciprocal Rank Fusion.

Formula:

```text
RRF Score = Sum (1 / (k + rank))
```

Where:
- `k = 60` is the RRF constant.
- `rank` is the position of a result in a retrieval list.

The combined results are ranked and the top candidates are passed to reranking.

### Step 6: Cross-Encoder Reranking

The BGE CrossEncoder evaluates the relevance of each query and retrieved chunk pair.

```python
CrossEncoder("BAAI/bge-reranker-base")
```

The highest-scoring chunks are selected, subject to the configured minimum score.

### Step 7: LLM-Based Sentence Selection

The selected chunks are converted into numbered sentences.

Qwen3 receives:
- The user question.
- Numbered original document sentences.
- Instructions to select only relevant sentence IDs.

Pydantic validates the structured response:

```python
class Selection(BaseModel):
    sentence_ids: list[int]
```

The application checks the selected IDs against the allowed sentence IDs to reject invented references.

### Step 8: Verbatim Answer Generation

The application retrieves the original sentences using their IDs.

The LLM does not rewrite or generate the final answer.

Example:

```text
- Machine learning is a subset of artificial intelligence. (page 12)

- Deep learning uses multiple layers of neural networks. (page 18)
```

If no relevant sentences are found:

```text
The information is not available in the document.
```

---

## 8. How to Run

Navigate to the project directory:

```bash
cd your_project_folder
```

Run the Python application:

```bash
python main.py
```

Expected output:

```text
Building index...

Ready: 1250 sentences, 320 chunks.

Ask your question (or 'exit'):
```

Enter a question:

```text
What is machine learning?
```

Example answer:

```text
- Machine learning is a subset of artificial intelligence. (page 12)

- It enables systems to learn patterns from data. (page 13)
```

To exit:

```text
exit
```

---

## 9. Generated Files

| File | Purpose |
|---|---|
| `main.py` | Main Extractive RAG implementation |
| `chunks.csv` | Exported document chunks |
| `README.md` | Project documentation |

The FAISS index and BM25 index are created in memory when the application starts. They are not currently persisted to disk.

---

## 10. Extractive RAG vs Traditional Generative RAG

| Aspect | Extractive RAG | Generative RAG |
|---|---|---|
| Retrieval | Retrieves document passages | Retrieves document passages |
| LLM Role | Selects relevant sentences | Generates answers |
| Answer | Original document text | Newly generated text |
| Hallucination Risk | Reduced by returning source text | Depends on retrieval and generation |
| Page References | Preserved from source metadata | Must be explicitly maintained |
| Answer Rewriting | No | Yes |

**Key Advantage:** Extractive RAG provides answers using original document sentences, making it useful when preserving source wording and traceability is important.

---

## 11. Current Limitations

1. Scanned PDFs require OCR before text extraction.
2. Complex tables may not be extracted correctly.
3. Heading detection depends on PDF font size and formatting.
4. The reranking threshold may require tuning for different documents.
5. Semantic retrieval quality depends on embedding performance.
6. Large PDFs may require more memory and indexing time.
7. The FAISS and BM25 indexes are rebuilt every time the application starts.
8. Sentence selection depends on the LLM correctly identifying relevant sentence IDs.
9. The current implementation does not provide a web interface or REST API.
10. Page references indicate the original PDF page, starting from page 1.

---

## 12. Future Improvements

- Persistent FAISS indexing to avoid rebuilding embeddings.
- OCR integration for scanned PDFs.
- Better table extraction and structured table retrieval.
- Multi-PDF document support.
- Metadata filtering by chapter and section.
- Query expansion for improved retrieval.
- Retrieval evaluation using Precision@K, Recall@K and MRR.
- Configurable reranking thresholds.
- FastAPI integration for REST API access.
- Streamlit or React-based user interface.
- Source sentence highlighting in PDF documents.
- Support for downloadable answers with citations.

---

## 13. Conclusion

This project demonstrates an Extractive RAG architecture combining dense search, sparse search, hybrid retrieval, cross-encoder reranking and structured LLM sentence selection.

Its primary goal is to provide accurate, document-grounded answers while maintaining the original wording and page-level traceability.

**The LLM selects the answer; the original PDF provides the answer.**
