# Embeddings and Semantic Search: Simple Guide for Interviews

This guide explains Module 1 of the workshop ([demo.py](modules/1_embeddings/demo.py)) in simple words, then gives you interview questions with ready answers.

**How to use it:** read Parts 1–3 once to understand the ideas. Before the interview, revise Part 5 (Q&A) and Part 6 (cheat sheet).

---

## Part 1: The big idea

Computers don't understand words. They understand numbers.

So we turn text into numbers in a special way: **texts with similar meaning get similar numbers.** These numbers are called an **embedding**.

Once text is numbers, we can do math to find which texts mean the same thing.

**Why this matters:**

| You search for | Normal (keyword) search finds | Meaning-based search also finds |
|---|---|---|
| "can't log in after changing password" | Only text with those exact words | "Invalid credentials after password reset" |
| "database timing out" | Only text with "database" and "timing out" | "Connection pool exhausted" |

Meaning-based search is called **semantic search**. It is the first step of **RAG**.

---

## Part 2: Five words you must know

### 1. Embedding
A list of numbers that represents the meaning of a text.
```
"Users can't log in"  →  [0.023, -0.041, 0.007, ...]   (1536 numbers)
```
- One number alone means nothing. Only the whole list together has meaning.
- **Dimension** = how many numbers are in the list. Our model gives 1536.

**Think of it like:** GPS coordinates for meaning. Similar sentences live close together on the map.

### 2. Embedding model
The AI model that turns text into an embedding. We use **`text-embedding-3-small`** from OpenAI (through OpenRouter). It's cheap (about $0.02 per 1 million tokens) and good enough for most work.

### 3. Cosine similarity
A score that says how similar two embeddings are.

| Score | Meaning |
|---|---|
| Close to 1 | Very similar |
| Close to 0 | Not related |
| -1 | Opposite |

**Think of it like:** two arrows. If they point the same way, the texts are similar.

Formula (good to know, rarely asked in detail):
```
cos(θ) = (A · B) / (|A| × |B|)
```

> In practice, scores are usually between 0.1 and 0.7. Use them to **compare** results with each other, not as percentages.

### 4. Semantic search
Search by meaning:
1. Turn every document into an embedding (do this once and save it).
2. Turn the user's question into an embedding, **using the same model**.
3. Compare the question with every document using cosine similarity.
4. Return the top few (called **top-K**, for example top 5).

### 5. RAG (Retrieval-Augmented Generation)
**Find** the right documents first, then **give them to an LLM** so it can write a correct answer.
```
Question → Embed → Find similar documents → Send them to the LLM → Answer
```
Embeddings power the "find" step.

---

## Part 3: What the code does, step by step

| Step | What happens | Code |
|---|---|---|
| 0. Setup | Load the API key from the `.env` file and connect to OpenRouter | [demo.py:58-69](modules/1_embeddings/demo.py#L58-L69) |
| 1. Prepare text | Join each ticket's title and description (more text = better meaning) | [demo.py:149-152](modules/1_embeddings/demo.py#L149-L152) |
| 2. Embed tickets | Send all 20 tickets in **one** call and get a 20 × 1536 table of numbers | [demo.py:164-168](modules/1_embeddings/demo.py#L164-L168) |
| 3. Embed question | Turn the user's question into numbers with the **same model** | [demo.py:226-227](modules/1_embeddings/demo.py#L226-L227) |
| 4. Compare | Get one similarity score per ticket (20 scores) | [demo.py:255](modules/1_embeddings/demo.py#L255) |
| 5. Pick top 5 | Sort the scores from high to low and keep the first 5 | [demo.py:287](modules/1_embeddings/demo.py#L287) |
| 6. Chart | Draw a heatmap that shows which tickets are similar | [demo.py:337-403](modules/1_embeddings/demo.py#L337-L403) |
| 7. More tests | Try other questions to show that matching by meaning works | [demo.py:427-446](modules/1_embeddings/demo.py#L427-L446) |

### The key lines explained

**Connecting to OpenRouter**
```python
client = OpenAI(api_key=os.getenv('OPENROUTER_API_KEY'),
                base_url="https://openrouter.ai/api/v1")
```
OpenRouter accepts the same requests as OpenAI. So we use the normal OpenAI library and only change the URL and the key.

**Embedding all tickets in one call**
```python
response = client.embeddings.create(input=ticket_texts, model=embedding_model)
embeddings = np.array([d.embedding for d in response.data])   # 20 rows × 1536 numbers
```
Sending everything in one call (**batching**) is faster and cheaper than 20 separate calls.

**Comparing the question with all tickets**
```python
similarities = cosine_similarity(query_embedding, embeddings)[0]   # 20 scores
```

**Picking the top 5**
```python
top_indices = np.argsort(similarities)[::-1][:5]
```
- `argsort` sorts from low to high
- `[::-1]` flips it to high to low
- `[:5]` keeps the first 5

---

## Part 4: Real-world problems and fixes

Saying these in an interview shows you understand more than the demo.

| Problem | Simple fix |
|---|---|
| **Too many documents** (millions): comparing with every one is slow | Use a **vector database** (FAISS, Pinecone, Chroma, pgvector). It uses shortcuts like **HNSW** to find close matches fast. |
| **Long documents**: models have a size limit (about 8,000 tokens) | **Chunking**: cut documents into small pieces (about 200–1000 tokens) with a little overlap. |
| **Exact codes and IDs** ("ERR_502", "TICK-001") match badly | **Hybrid search**: combine keyword search (BM25) with embedding search. |
| **Top results not precise enough** | **Re-ranking**: get the top 50, then re-sort them with a more careful model (a cross-encoder). |
| **Too many API calls** (error 429) | Send in batches, wait and retry, and save embeddings so you don't make them twice. |
| **Changed embedding model** | Re-embed **all** documents. Old and new numbers can't be mixed. |
| **API key safety** | Keep it in `.env`, and keep `.env` out of git. |

---

## Part 5: Interview questions and answers

Each question has a **short answer** to say first and an **example** if they ask for more.

### Basics

**Q1. What is an embedding?**
- **Answer:** A list of numbers that represents the meaning of text. Texts with similar meaning get similar numbers.
- **Example:** "I forgot my password" and "I can't remember my login" get numbers that are close together.

**Q2. What is cosine similarity?**
- **Answer:** A score from -1 to 1 that tells how similar two embeddings are. Higher means more similar.
- **Example:** Two arrows pointing the same way are similar. Arrows pointing different ways are not.

**Q3. Why cosine similarity and not normal distance?**
- **Answer:** Cosine looks only at direction, not size, so a short text and a long text on the same topic still match. It also works well with many dimensions.
- **Bonus point:** OpenAI embeddings already have length 1, so cosine similarity and the simple dot product give the same result.

**Q4. What is semantic search?**
- **Answer:** Searching by meaning instead of exact words.
- **Example:** "app crashes on iPhone" finds "iOS app closes suddenly", even with different words.

**Q5. Keyword search vs embedding search?**
- **Answer:** Keyword search matches the same words. Embedding search matches the same meaning. Using both (**hybrid search**) usually works best.
- **Example:** Keyword search is better for "TICK-001". Embedding search is better for "login problem".

### Doing it correctly

**Q6. Can I use one model for the documents and another for the question?**
- **Answer:** No. Each model makes its own kind of numbers, so you can't compare numbers from two different models.
- **Example:** Like comparing a price in rupees with a price in dollars without converting.

**Q7. What happens if we switch to a new embedding model?**
- **Answer:** All old embeddings become useless. We must embed every document again with the new model.

**Q8. Why do we join the title and description before embedding?**
- **Answer:** More text gives more context, so the embedding captures the meaning better. "Login issue" alone says very little.

**Q9. Why send all texts in one API call?**
- **Answer:** One call is faster and cheaper than many, and it helps stay under the rate limit.
- **Example:** One shopping trip for 20 items instead of 20 trips.

**Q10. What is a rate limit?**
- **Answer:** The API allows only a certain number of calls per minute. Going over gives error 429.
- **Fix:** Send in batches, and wait and try again (retry with backoff).

### Limits and scaling

**Q11. Where do embeddings work badly?**
- **Answer:**
  - Exact codes and IDs like "ERR_502"
  - "Not" sentences: "payment working" and "payment NOT working" can look similar
  - Very long text, where the meaning gets blurred
- **Fix:** Add keyword search, and cut long text into chunks.

**Q12. How do you search millions of documents fast?**
- **Answer:** Use a vector database with an index like **HNSW**. It finds close matches without checking every document.
- **Example:** Like using a book's index instead of reading every page.

**Q13. What is chunking and why is it needed?**
- **Answer:** Cutting long documents into small pieces before embedding. Models have a size limit, and small pieces give clearer meaning.

**Q14. What is a bi-encoder vs a cross-encoder?**
- **Answer:**
  - **Bi-encoder:** turns the question and documents into numbers separately. Fast. This demo uses one.
  - **Cross-encoder:** reads the question and document together. More accurate but slow, so it's used only to re-sort the top results.

**Q15. How do you check if search results are good?**
- **Answer:** Make a small test set of questions with known correct documents. Check how often the correct document appears in the top 5 (**Recall@5**). Other measures are **MRR** and **nDCG**.

### Big picture

**Q16. What is RAG and where do embeddings fit?**
- **Answer:** RAG finds the right documents first, then gives them to an LLM to write the answer. Embeddings are used in the "find" step.

**Q17. Why use OpenRouter with the OpenAI library?**
- **Answer:** OpenRouter accepts the same request format as OpenAI, so the code stays the same and only the URL and key change. This makes switching providers easy.

**Q18. Where do you keep the API key?**
- **Answer:** In a `.env` file that is never uploaded to git. Never write the key directly in the code.

---

## Part 6: Last-minute cheat sheet

| Topic | One line to remember |
|---|---|
| Embedding | Text → numbers that capture meaning |
| Cosine similarity | Score of how similar two texts are (higher = more similar) |
| Same model | Always use the same model for the question and the documents |
| Batching | Many texts in one call: faster and cheaper |
| Error 429 | Too many calls: wait and retry |
| Weak spots | Exact IDs and "not" sentences: add keyword search |
| Scale | Vector database + HNSW |
| Chunking | Cut long text into small pieces |
| Re-ranking | Re-sort the top results with a more careful model |
| RAG | Find documents first, then the LLM writes the answer |

---

## Part 7: Explain your project in 30 seconds

> "I built a search system for support tickets that finds results by meaning. Each ticket's title and description are turned into an embedding (1536 numbers) using OpenAI's text-embedding-3-small through OpenRouter, all in one batched API call. When a user asks a question, I embed it with the same model, compare it with every ticket using cosine similarity, and return the top 5. So 'can't log in after changing password' finds 'invalid credentials after reset' even though the words differ. This is the retrieval step of RAG. For a bigger system, I'd use a vector database with HNSW, add keyword search for exact IDs, and re-rank the top results."

---

## Part 8: Common errors

| Error | Why it happens | Fix |
|---|---|---|
| `401` / `AuthenticationError` | API key missing or typed wrong. Example: `OPENROUTER_API_KEY=OPENROUTER_API_KEY=sk-...` (name written twice) | The line must be exactly `OPENROUTER_API_KEY=sk-or-...` |
| `429 Too Many Requests` | Too many calls too fast | Batch, then wait and retry |
| `400` (too long) | Text is over the model's size limit | Chunk the text |
| `FileNotFoundError` | Script run from the wrong folder | `cd modules/1_embeddings` first |
| Bad search results | Different models mixed, or too little text | Same model everywhere, add more context |

---

## How to run

```bash
cd modules/1_embeddings
python demo.py
```
You need a `.env` file in the project root with `OPENROUTER_API_KEY=sk-or-...`.
