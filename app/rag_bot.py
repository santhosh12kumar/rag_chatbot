"""Extractive RAG: hybrid search + reranking + verbatim answers with page numbers.

pip install pymupdf faiss-cpu numpy rank-bm25 sentence-transformers langchain-ollama pydantic
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
"""
import re
import pandas as pd
import faiss
import numpy as np
import pymupdf
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

FILE_PATH = "AI_ML_Fundamentals_RAG_Knowledge_Guide.pdf"

CHUNK_SENTENCES = 5      # sentences per chunk
CHUNK_OVERLAP = 2        # sentences shared by neighbouring chunks
FETCH_K = 20             # candidates from each retriever
TOP_K = 4                # chunks kept after reranking
MIN_RERANK_SCORE = 0.05  # below this = not in the document (tune on your PDF)
NOT_FOUND = "The information is not available in the document."

# qwen3-embedding works better when the QUERY (not the document) has an instruction
QUERY_PREFIX = ("Instruct: Given a question, retrieve passages that answer it\n"
                "Query: ")


class Selection(BaseModel):
    sentence_ids: list[int]


# ---------- 1. Load PDF as sentences and table rows, tagged with headings ----------
def load_sentences(path):
    sentences, chapter, section = [], "", ""
    with pymupdf.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            items = []  # (y position, kind, content)
            tables = page.find_tables().tables
            for table in tables:
                header, *rows = [[" ".join((c or "").split()) for c in row]
                                 for row in table.extract()]
                for n, row in enumerate(rows):  # one row = one complete fact
                    text = " | ".join(f"{h}: {c}" if h else c
                                      for h, c in zip(header, row))
                    items.append((table.bbox[1] + n * 0.01, "row", text))

            for block in page.get_text("dict")["blocks"]:
                lines = block.get("lines", [])
                if not lines:
                    continue
                box = pymupdf.Rect(block["bbox"])
                center = (box.tl + box.br) / 2
                if any(center in pymupdf.Rect(t.bbox) for t in tables):
                    continue  # already read as table rows
                spans = [sp for ln in lines for sp in ln["spans"]]
                parts = ["".join(sp["text"] for sp in ln["spans"]) for ln in lines]
                if re.search(r"Page \d+ of \d+", " ".join(parts)):
                    continue  # repeated header / footer
                if all("Courier" in sp["font"] for sp in spans):
                    items.append((box.y0, "code", "\n".join(parts)))
                    continue
                text = " ".join(re.sub(r"-\n(?=[a-z])", "", "\n".join(parts)).split())
                size = spans[0]["size"]
                bold = all("Bold" in sp["font"] for sp in spans if sp["text"].strip())
                kind = "text"
                if bold and size >= 14:
                    kind = "chapter"
                elif bold and size >= 10.5:
                    kind = "section"
                items.append((box.y0, kind, text))

            for _, kind, text in sorted(items, key=lambda x: x[0]):
                if kind == "chapter":
                    chapter, section = re.sub(r"^\d+\.\s*", "", text), ""
                    continue
                if kind == "section":
                    section = text
                    continue
                parts = [text]
                if kind == "text":
                    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s*[•▪●]\s*", text)
                for part in parts:
                    if len(part) > 2:
                        sentences.append({"text": part, "page": page_no,
                                         "chapter": chapter, "section": section})
    # df=pd.DataFrame(sentences)
    # df.to_csv('my_data.csv', index=False)
    return sentences


# ---------- 2. Sentence-window chunks that never cross a section ----------
def make_chunks(sentences):
    groups = {}
    for i, s in enumerate(sentences):
        groups.setdefault((s["chapter"], s["section"]), []).append(i)

    chunks = []
    step = CHUNK_SENTENCES - CHUNK_OVERLAP
    for (chapter, section), members in groups.items():
        for start in range(0, len(members), step):
            ids = members[start:start + CHUNK_SENTENCES]
            body = " ".join(sentences[i]["text"] for i in ids)
            chunks.append({"ids": ids, "text": f"{chapter} - {section}: {body}"})
            if ids[-1] == members[-1]:
                break
    df=pd.DataFrame(chunks)
    df.to_csv("chunks.csv",index=False,)
    return chunks


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class ExtractiveRAG:
    def __init__(self, path):
        self.sentences = load_sentences(path)
        if not self.sentences:
            raise ValueError("No text found. A scanned PDF needs OCR first.")
        self.chunks = make_chunks(self.sentences)
        texts = [c["text"] for c in self.chunks]

        # Dense index (cosine similarity = inner product of normalized vectors)
        self.embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
        vectors = np.array(self.embeddings.embed_documents(texts), dtype="float32")
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

        # Keyword index
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

        self.reranker = CrossEncoder("BAAI/bge-reranker-base")

        llm = ChatOllama(model="qwen3:4b", temperature=0,
                         reasoning=False, num_ctx=8192)
        self.selector = llm.with_structured_output(Selection, method="json_schema")

    # ---------- Question names a heading -> return that whole section ----------
    def match_heading(self, query):
        filler = {"explain", "describe", "what", "is", "are", "the", "about",
                  "me", "tell", "define", "of", "a", "an", "please"}
        wanted = set(tokenize(query)) - filler
        for key in ("section", "chapter"):
            found = [x for x in self.sentences
                     if wanted and set(tokenize(x[key])) - filler == wanted]
            if found:
                return found
        return []

    # ---------- 3. Hybrid search with Reciprocal Rank Fusion ----------
    def hybrid_search(self, query):
        vector = np.array([self.embeddings.embed_query(QUERY_PREFIX + query)],
                          dtype="float32")
        faiss.normalize_L2(vector)
        _, found = self.index.search(vector, min(FETCH_K, len(self.chunks)))
        dense = [int(i) for i in found[0]]

        scores = self.bm25.get_scores(tokenize(query))
        sparse = [int(i) for i in np.argsort(scores)[::-1][:FETCH_K] if scores[i] > 0]

        fused = {}
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)[:FETCH_K]

    # ---------- 4. Cross-encoder reranking ----------
    def rerank(self, query, candidates):
        scores = self.reranker.predict(
            [(query, self.chunks[i]["text"]) for i in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [i for i, score in ranked[:TOP_K] if score >= MIN_RERANK_SCORE]

    # ---------- 5. LLM only picks sentence numbers, it never writes the answer ----------
    def ask(self, query):
        section = self.match_heading(query)
        if section:
            return section

        top = self.rerank(query, self.hybrid_search(query))
        if not top:
            return []

        ids = sorted({s for c in top for s in self.chunks[c]["ids"]})
        context = "\n".join(f"[{i}] {self.sentences[i]['text']}" for i in ids)

        result = self.selector.invoke([
            ("system",
             "Select the numbered sentences that directly answer the question. "
             "Choose as few as possible, but include every sentence needed for a "
             "complete answer (for example, all items of a list). "
             "If no sentence answers it, return an empty list."),
            ("human", f"Sentences:\n{context}\n\nQuestion: {query}"),
        ])

        allowed = set(ids)  # reject any number the model invents
        return [self.sentences[i]
                for i in sorted(set(result.sentence_ids)) if i in allowed]


def main():
    print("Building index...")
    rag = ExtractiveRAG(FILE_PATH)
    print(f"Ready: {len(rag.sentences)} sentences, {len(rag.chunks)} chunks.")

    while True:
        query = input("\nAsk your question (or 'exit'): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        answer = rag.ask(query)
        if not answer:
            print(NOT_FOUND)
        for sentence in answer:
            print(f"- {sentence['text']}  (page {sentence['page']})")


if __name__ == "__main__":
    main()
