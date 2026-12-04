# Module 1: Embeddings and Semantic Search (Technical Guide and Interview Prep)

This guide explains what [demo.py](demo.py) does, the reasons behind each step, and the questions interviewers usually ask about it.

---

## 1. The problem in one sentence

**Keyword search matches words. Semantic search matches meaning.**

| Query | Keyword search finds | Semantic search also finds |
|---|---|---|
| "can't log in after changing password" | Only docs containing those words | "Invalid credentials after password reset", "auth failures" |
| "database timing out" | Only "database" + "timing out" | "Connection pool exhausted" |

Embeddings make semantic search possible, and semantic search is the **"R" (Retrieval) in RAG**.

---

## 2. Core concepts

### 2.1 What is an embedding?
An **embedding** is a fixed-length list of floating-point numbers (a vector) that represents the meaning of a piece of text.

```
"Users can't log in"  →  [0.023, -0.041, 0.007, ... ]   (1536 numbers)
```

- It is produced by a neural network (the **embedding model**), trained so that texts with similar meanings get vectors that point in similar directions.
- You can't read meaning from a single number. Meaning shows up only in the **relationship between vectors**.
- **Dimension** is the length of the vector. `text-embedding-3-small` gives 1536 and `text-embedding-3-large` gives 3072.

**Analogy:** think of a map where every sentence gets coordinates. "cat" and "dog" sit close together and "python (language)" sits far away. Embeddings are that map, but with 1536 axes instead of 2.

### 2.2 Cosine similarity
To compare two vectors, we measure the **angle** between them:

```
cos(θ) = (A · B) / (‖A‖ × ‖B‖)
```

| Value | Meaning |
|---|---|
| 1 | Same direction, very similar |
| 0 | Perpendicular, unrelated |
| -1 | Opposite |

In practice, scores from OpenAI embeddings usually fall between about **0.1 and 0.7**. Treat them as relative: compare one result's score with another's. Don't read them as absolute percentages.

**Why cosine and not Euclidean distance?**
- It looks only at **direction**, not length, so a long document and a short one about the same topic still match.
- It behaves well in high dimensions (Euclidean distances tend to look alike there, which is the "curse of dimensionality").
- **Bonus fact:** OpenAI embeddings are already **normalized to length 1**, so cosine similarity equals the plain **dot product**. That's why vector databases often use "inner product" as the metric.

### 2.3 Semantic search (top-K retrieval)
1. Embed every document once and store the vectors.
2. Embed the user's query **with the same model**.
3. Compute the similarity between the query and every document.
4. Sort the scores and return the **top K**.

---

## 3. Code walkthrough of `demo.py`

### Step 0: Setup ([demo.py:58-69](demo.py#L58-L69))
```python
load_dotenv()
client = OpenAI(api_key=os.getenv('OPENROUTER_API_KEY'),
                base_url="https://openrouter.ai/api/v1")
```
- `load_dotenv()` reads the `.env` file into environment variables, so keys **never go in code or git**.
- **OpenRouter** is an API gateway that speaks the **OpenAI-compatible API**. That lets us reuse the `openai` Python SDK and only change `base_url`. Interview point: this is a common pattern for avoiding vendor lock-in.

### Step 1: Prepare text ([demo.py:149-152](demo.py#L149-L152))
```python
ticket_texts = [f"{t['title']}. {t['description']}" for t in tickets]
```
Combining title and description gives the model more context, which produces a better embedding. A title like "Login issue" on its own carries little meaning.

### Step 2: Batch embedding ([demo.py:164-168](demo.py#L164-L168))
```python
response = client.embeddings.create(input=ticket_texts, model=embedding_model)
embeddings = np.array([d.embedding for d in response.data])   # shape (20, 1536)
```
- **Batching** sends all 20 texts in **one** API call. That means fewer round trips, lower latency, and less exposure to rate limits.
- The result is a **matrix**: one row per ticket and 1536 columns.

**Rate limits and cost (the ⚠️ comment at line 160):**
- APIs limit **requests per minute** and **tokens per minute**. Going over the limit returns **HTTP 429**.
- In production you handle this with **batching**, **retries with exponential backoff**, and **caching embeddings** (you never need to re-embed unchanged text).
- Cost is roughly $0.02 per 1M tokens for `text-embedding-3-small`. That's very cheap, so the real expense is usually the LLM call, not the embedding call.

### Step 3: Embed the query ([demo.py:226-227](demo.py#L226-L227))
**Use the same model as the documents.** Different models produce incompatible vector spaces, so comparing their vectors is meaningless. Comparing them is like comparing GPS coordinates with postal codes.

### Step 4: Similarity ([demo.py:255](demo.py#L255))
```python
similarities = cosine_similarity(query_embedding, embeddings)[0]
```
Shapes: `(1, 1536)` vs `(20, 1536)` gives `(1, 20)`, and `[0]` turns that into `(20,)`, one score per ticket.

### Step 5: Top-K ([demo.py:287](demo.py#L287))
```python
top_indices = np.argsort(similarities)[::-1][:top_k]
```
`argsort` sorts ascending, `[::-1]` reverses the order so the highest score comes first, and `[:5]` keeps the top 5.
*Optimization you can mention:* `np.argpartition` finds the top K in O(N) instead of O(N log N).

### Step 6: Visualization ([demo.py:337-403](demo.py#L337-L403))
- A **heatmap** of pairwise cosine similarities shows the true relationships.
- **t-SNE, UMAP, and PCA** project vectors down to 2D but **lose information** and can mislead you. The similarity scores are the ground truth.

### Step 7: Multiple queries ([demo.py:427-446](demo.py#L427-L446))
This step shows that matches work even with no shared words, for example "App crashes on iPhone" matching an iOS crash ticket.

---

## 4. Where this fits in RAG

```
             INDEXING (offline, once)
Documents → Chunk → Embed → Store in Vector DB

             QUERY TIME (online, every request)
Question → Embed → Similarity search → Top-K chunks → LLM prompt → Answer
```

This module covers **Embed** and **Similarity search**. The demo does brute-force search in NumPy. Real systems use a **vector database** with approximate search (covered in Module 2).

---

## 5. Production considerations (shows seniority in interviews)

| Topic | What to say |
|---|---|
| **Scale** | Brute force is O(N) per query, which is fine for thousands of vectors. For millions, use **ANN (Approximate Nearest Neighbor)** indexes such as **HNSW** or **IVF** in FAISS, Pinecone, Chroma, pgvector, Qdrant, or Weaviate. |
| **Token limit** | Embedding models have an input limit (about 8191 tokens for OpenAI). Long docs must be **chunked**. |
| **Chunking** | Chunks that are too large give diluted meaning. Chunks that are too small lose context. Typical size is 200–1000 tokens with overlap. |
| **Model change** | If you switch models you must **re-embed the whole corpus**. |
| **Hybrid search** | Combine **BM25 (keyword)** with **vector search**. Embeddings are weak on exact IDs, error codes, and rare names like "TICK-001" or "ERR_502". |
| **Re-ranking** | Retrieve the top 50 with vectors, then re-rank with a **cross-encoder** for precision. |
| **Dimension reduction** | `text-embedding-3` supports a `dimensions` parameter (Matryoshka embeddings), which trades a little accuracy for less storage and faster search. |
| **Security** | Keys go in `.env` and `.env` goes in `.gitignore`. Never commit keys. |

---

## 6. Common errors (including the one we hit)

| Error | Cause | Fix |
|---|---|---|
| `401 Missing Authentication header` / `AuthenticationError` | API key missing or malformed. In our case `.env` had `OPENROUTER_API_KEY=OPENROUTER_API_KEY=sk-...` (the variable name was pasted twice). | The line must be exactly `OPENROUTER_API_KEY=sk-or-...` |
| `429 Too Many Requests` | Rate limit exceeded | Batch requests, use exponential backoff, slow down |
| `400` context length | Text longer than the model's token limit | Chunk the text |
| Poor or irrelevant results | Mixed models, too little text, bad chunking | Use the same model everywhere, add context, tune chunks |
| `FileNotFoundError` on the tickets file | Script run from the wrong folder (it uses the relative path `../../data`) | `cd modules/1_embeddings` first |

---

## 7. Interview questions and model answers

**Q1. What is an embedding?**
A dense vector representation of text produced by a neural network. Semantically similar texts map to nearby vectors, which lets us compare meaning mathematically.

**Q2. Why cosine similarity rather than Euclidean distance?**
Cosine measures direction, not magnitude, so it isn't affected by text length and works well in high dimensions. For normalized vectors (like OpenAI's) cosine, dot product, and Euclidean distance all produce the **same ranking**.

**Q3. Can you use different models for the query and the documents?**
No. Each model defines its own vector space, so vectors from different models can't be compared.

**Q4. What's the difference between sparse and dense retrieval?**
Sparse retrieval (TF-IDF/BM25) uses high-dimensional vectors that are mostly zero and represent word counts, so it matches exact terms. Dense retrieval (embeddings) uses compact vectors that are all non-zero, so it matches meaning. **Hybrid** retrieval combines both.

**Q5. How do you search 100 million vectors quickly?**
Use an ANN index such as HNSW (a graph-based index) or IVF/PQ (clustering plus compression). It trades a little recall for search that is orders of magnitude faster.

**Q6. Where do embeddings fail?**
Exact matches (IDs, codes, SKUs), negation ("not working" vs "working" can score as similar), domain jargon the model never saw, and very long texts (meaning gets averaged out).

**Q7. How would you evaluate retrieval quality?**
Build a labeled set of query and relevant-document pairs, then measure **Recall@K**, **Precision@K**, **MRR**, and **nDCG**.

**Q8. Why batch embedding calls?**
Fewer HTTP round trips, higher throughput, and better handling of rate limits.

**Q9. Why is OpenRouter usable with the OpenAI SDK?**
It exposes an OpenAI-compatible REST API, so you only change `base_url` and the API key. That makes switching providers easy.

**Q10. What happens when the embedding model is upgraded?**
All stored vectors become incompatible, so you re-embed the full corpus, typically into a new index, and then switch traffic over to it.

**Q11. What's a bi-encoder vs a cross-encoder?**
A bi-encoder embeds the query and the document **separately**. That's fast, and document vectors can be precomputed (this demo uses one). A cross-encoder reads the query and document **together**, which is more accurate but slow, so it's used for re-ranking a small candidate set.

---

## 7B. The same questions in very simple language

Each answer has a **simple answer** (what to say) and an **example** (to help you remember).

**Q1. What is an embedding?**
- **Simple answer:** An embedding turns text into a list of numbers. Texts with similar meaning get similar numbers.
- **Example:** "I forgot my password" and "I can't remember my login" get numbers that are close to each other.

**Q2. What is cosine similarity?**
- **Simple answer:** It is a score that tells how similar two texts are. A higher score means more similar.
- **Example:** Think of two arrows. If they point the same way, the texts are similar. If they point different ways, the texts are different.

**Q3. Why use cosine similarity and not plain distance?**
- **Simple answer:** Cosine looks only at the direction, not the size. So a short text and a long text about the same topic still match.
- **Example:** A one-line complaint and a full-page complaint about login problems should still count as similar.

**Q4. Can I use one model for the documents and another for the question?**
- **Simple answer:** No. Every model makes its own kind of numbers, so numbers from two models can't be compared.
- **Example:** It's like comparing a price in rupees with a price in dollars without converting.

**Q5. What is semantic search?**
- **Simple answer:** Search by meaning, not by exact words.
- **Example:** Searching "app crashes on iPhone" also finds "iOS app closes suddenly", even though the words are different.

**Q6. What is the difference between keyword search and embedding search?**
- **Simple answer:** Keyword search matches the same words. Embedding search matches the same meaning. Using both together is called **hybrid search**, and it usually works best.
- **Example:** Keyword search is good for "TICK-001". Embedding search is good for "login problem".

**Q7. Why do we send all texts in one API call (batching)?**
- **Simple answer:** One big call is faster and cheaper than many small calls, and it helps us stay under the API's rate limit.
- **Example:** Buying 20 items in one shopping trip instead of making 20 separate trips.

**Q8. What is a rate limit?**
- **Simple answer:** The API only allows a certain number of calls per minute. If you go over, you get error 429.
- **Fix:** Wait a little and try again (this is called "retry with backoff"), and send texts in batches.

**Q9. Where do embeddings work badly?**
- **Simple answer:**
  - Exact codes and IDs like "ERR_502" or "TICK-001"
  - "Not" sentences: "payment working" and "payment NOT working" can look similar
  - Very long text, where the meaning gets mixed up
- **Fix:** Add keyword search for IDs and cut long text into smaller pieces (chunking).

**Q10. How do you search millions of documents quickly?**
- **Simple answer:** Use a **vector database** (like FAISS, Pinecone, or Chroma). It uses smart shortcuts (like **HNSW**) to find close vectors without checking every single one.
- **Example:** Like using the index of a book instead of reading every page.

**Q11. What is chunking and why do we need it?**
- **Simple answer:** Cutting long documents into small pieces before embedding. Models have a size limit, and small pieces give more focused meaning.

**Q12. What happens if we change the embedding model?**
- **Simple answer:** All old numbers become useless. We must embed all documents again with the new model.

**Q13. How do you check if search results are good?**
- **Simple answer:** Make a small list of questions with the correct answers. Then check how often the correct document appears in the top 5 results (this is called **Recall@5**).

**Q14. What is RAG, and where do embeddings fit?**
- **Simple answer:** RAG = find the right documents first, then give them to the LLM to write the answer. Embeddings are used in the "find" step.
- **Flow:** Question → embed → find similar documents → send to LLM → answer.

**Q15. Why use OpenRouter with the OpenAI library?**
- **Simple answer:** OpenRouter accepts the same request format as OpenAI. So we keep the same code and just change the URL and the key. This makes switching providers easy.

**Q16. Where do you keep the API key?**
- **Simple answer:** In a `.env` file, which is not uploaded to git. Never put the key directly in the code.

**Q17. What is a bi-encoder vs a cross-encoder?**
- **Simple answer:**
  - **Bi-encoder:** turns the question and the document into numbers separately. It is fast. This demo uses this.
  - **Cross-encoder:** reads the question and the document together. It is more accurate but slow, so it is used only to re-sort the top few results.

### Quick revision: one-line answers

| Topic | One line |
|---|---|
| Embedding | Text → numbers that capture meaning |
| Cosine similarity | Score of how similar two texts are |
| Same model | Always use the same model for the question and the documents |
| Batching | Send many texts in one call (faster, cheaper) |
| Rate limit (429) | Too many calls, so wait and retry |
| Weakness | Bad with exact IDs and "not" sentences, so add keyword search |
| Scale | Vector database + HNSW |
| Chunking | Cut long text into small pieces |
| RAG | Find documents first, then the LLM writes the answer |

---

## 8. 30-second elevator pitch

> "I built a semantic search system over support tickets. Each ticket's title and description are converted into a 1536-dimensional vector using OpenAI's text-embedding-3-small through OpenRouter, in a single batched call. At query time I embed the question with the same model, compute cosine similarity against all ticket vectors, and return the top-K. This retrieves by meaning, so 'can't log in after changing password' finds 'invalid credentials after reset'. It's the retrieval layer of a RAG pipeline. At scale I'd move to a vector DB with an HNSW index, add hybrid BM25 search for exact IDs, and use a cross-encoder re-ranker."

---

## 9. How to run

```bash
cd modules/1_embeddings
python demo.py
```
Requires `.env` in the project root containing `OPENROUTER_API_KEY=sk-or-...`.
