# RAG Learning — Python and Generative AI Foundations

## Overview

An incremental, hands-on learning project exploring Retrieval-Augmented Generation (RAG), Python data structures, algorithm efficiency, software engineering and cloud AI architecture using a fictional insurance claims knowledge base.

The project focuses on understanding the underlying engineering concepts before integrating managed AI services such as Amazon Bedrock.

## 1. Architecture and mental model

RAG consists of three fundamental responsibilities:

- **Retrieval:** Find relevant information.
- **Augmentation:** Enrich the question with retrieved information.
- **Generation:** Produce a meaningful answer using that information.

```mermaid
flowchart TD
    subgraph Ingestion["Document preparation — once per startup"]
        A[Knowledge Base Documents] --> B[MiniLM Embedding Model]
        B --> C[Document Vectors]
        A --> D[Document Index]
    end

    subgraph Retrieval["R — Retrieval"]
        E[Customer Question] --> F[MiniLM Embedding Model]
        F --> G[Query Vector]
        G --> H[Cosine Similarity]
        C --> H
        H --> I[Top-K Min Heap]
        I --> J[Assemble Context]
        D --> J
    end

    subgraph Augmentation["A — Augmentation"]
        J --> K[Build Prompt]
        E --> K
    end

    subgraph Generation["G — Generation"]
        K --> L[Tokenisation]
        L --> M[FLAN-T5 Model]
        M --> N[Generated Token IDs]
        N --> O[Decoding]
        O --> P[Customer Answer]
    end
```

Document preparation should eventually be separated from online query processing so that embeddings are regenerated only when documents or embedding models change.

## 2. Understanding the technology stack

| Component | What it is | Why we need it |
|---|---|---|
| Python | Programming language | Application orchestration and retrieval algorithms |
| NumPy | Numerical computation library | Efficient numerical arrays |
| PyTorch | Machine learning computation framework | Executes neural network computations using tensors |
| Transformers | Model and tokenizer library | Loads and runs pretrained generative models |
| Sentence Transformers | Sentence embedding library | Simplifies text-to-vector conversion |
| MiniLM | Pretrained embedding model | Represents semantic meaning numerically |
| FLAN-T5 | Instruction-tuned generative model | Generates answers from prompts |
| heapq | Python standard library | Efficient Top-K candidate selection |

### Familiar engineering analogies

- PyTorch is the computational engine.
- Transformers is an interface for loading and operating pretrained models.
- MiniLM and FLAN-T5 contain learned model parameters.
- Tokenizers translate between human-readable text and model-readable token IDs.
- Python coordinates these components into an application.

These libraries are not separate AI models. They provide the tools and computational infrastructure used to execute models.

## 3. Current implementation

### Document preparation

- Document representation using Python lists and dictionaries.
- Document metadata, versioning and access classification.
- Sequential document lookup.
- Hash-based document indexing.
- Metadata-based public document filtering.
- Standalone non-overlapping, word-based document chunking.
- Input validation and residual chunk handling.

### Semantic retrieval

- Real document and query embeddings.
- In-memory vector storage.
- Cosine similarity implemented from first principles.
- Lazy similarity score generation using yield.
- Bounded min-heap for Top-K retrieval.
- Context assembly from matching documents.

### Augmentation

- Prompt construction using Python multiline f-strings.
- Instructions for grounded answer generation.
- Retrieved document context and customer question.
- Instructions for handling insufficient information.

### Generation

- FLAN-T5 model initialisation.
- Prompt tokenisation.
- Output token generation.
- Token decoding into readable text.

Full generation integration and runtime verification are the current milestone.

## 4. Understanding the two models

### Embedding model — all-MiniLM-L6-v2

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
```

**Input:** Text

**Output:** A 384-dimensional numerical vector.

```python
def generate_embedding(text: str) -> list[float]:
    embedding = model.encode(text)
    return embedding.tolist()
```

An embedding is a numerical representation of the meaning of text.

The same embedding model is used for documents and queries so that their vectors occupy a compatible vector space.

The model is initialised once and reused.

### Generation model — google/flan-t5-small

```python
from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM

model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)

llm_model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name
)
```

**Input:** Augmented prompt.

**Output:** Generated answer.

Unlike MiniLM, this model is designed to generate text.

## 5. Data transformation — follow the data

| Stage | Input | Output |
|---|---|---|
| Document preparation | Document collection | List of dictionaries |
| Document indexing | Documents | ID-to-document dictionary |
| Embedding | Text | List of 384 floats |
| Vector storage | Document embeddings | ID-to-vector dictionary |
| Similarity scoring | Query and document vectors | Generator of score tuples |
| Top-K retrieval | Similarity scores | List of selected tuples |
| Context assembly | Selected document IDs | Retrieved text |
| Augmentation | Query and context | Prompt string |
| Tokenisation | Prompt string | Model input tensors |
| Generation | Model input tensors | Generated token IDs |
| Decoding | Generated token IDs | Answer string |

The fundamental purpose of each function can be understood through its input, transformation and output.

## 6. Generation: Tokenise, Generate, Decode

```python
def generate_answer(prompt: str) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=100
    )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
```

### Tokenisation

Converts text into numerical token IDs understood by the model.

Tokens are not necessarily complete words. They may represent words, parts of words or punctuation.

### Tensor

A numerical data structure used for machine learning computation.

- Scalar: zero-dimensional tensor.
- Vector: one-dimensional tensor.
- Matrix: two-dimensional tensor.
- Higher-dimensional tensor: numerical data arranged along additional axes.

`return_tensors="pt"` requests PyTorch tensors.

### Keyword argument unpacking

```python
llm_model.generate(**inputs)
```

Conceptually equivalent to:

```python
llm_model.generate(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"]
)
```

The double asterisk unpacks mapping keys and values into named function arguments.

### Generation

The model uses the input tokens to generate output tokens.

`max_new_tokens=100` limits the number of newly generated tokens.

### Decoding

```python
tokenizer.decode(outputs[0], skip_special_tokens=True)
```

Converts the first generated token sequence into readable text and removes special control tokens.

## 7. End-to-end application flow

```python
# Document preparation
doc_index = build_document_index(documents)
doc_embedding = build_document_embeddings(documents)

# Customer question
query = "How can I track my insurance claim payment?"

# R — Retrieval
query_embedding = generate_embedding(query)

context = retrieve_context(
    query_embedding,
    doc_embedding,
    doc_index,
    1
)

# A — Augmentation
prompt = build_prompt(query, context)

# G — Generation
answer = generate_answer(prompt)

print(answer)
```

The retrieved context is supporting information. It is not necessarily the final answer.

Generation allows relevant information from multiple documents to be synthesised into a coherent response.

## 8. Time and space complexity

| Operation | Time complexity | Auxiliary space | Output space |
|---|---|---|---|
| Sequential document lookup | O(n) worst case | O(1) | O(1) |
| Public document filtering | O(n) | O(1) | O(n) worst case |
| Build dictionary index | O(n) average | O(1) | O(n) |
| Indexed document lookup | O(1) average | O(1) | O(1) |
| Document chunking | O(L) | O(L) | O(L) |
| Build document embeddings | O(n(E+d)) | O(d)* | O(nd) |
| Cosine similarity | O(d) | O(1) | O(1) |
| Generate similarity scores | O(nd) | O(1) | O(1)** |
| Top-K selection | O(n log(h+1)) | O(h) | O(h) |
| Context assembly | O(h+C) | O(h) | O(h+C) |
| Combined retrieval | O(nd+n log(h+1)+C) | O(h) | O(h+C) |

Where:

- n = number of documents.
- L = input document text length.
- d = embedding dimensions.
- k = requested number of results.
- h = min(k,n), assuming valid positive k.
- E = model inference cost for one embedding, excluding list conversion.
- C = total retrieved content length.

Auxiliary space excludes returned output. Hash operations assume average-case behaviour and bounded-size keys.

\* Excludes the embedding model's internal computational memory.

\** One yielded tuple at a time; materialising all scores would require O(n) storage.

LLM inference complexity is not included in retrieval complexity.

## 9. Python complexity analysis checklist

Always distinguish the individual operation from its execution context.

```python
for item in items:
    results.append(item)
```

- Individual append: amortised O(1).
- n append operations: O(n).
- Retained list storage: O(n).

### Common Python operations

| Operation | Time | Additional space |
|---|---|---|
| List indexing | O(1) | O(1) |
| List append | O(1) amortised | O(1) amortised growth |
| Dictionary lookup | O(1) average | O(1) |
| len() on list or string | O(1) | O(1) |
| enumerate() iterator creation | O(1) | O(1) |
| zip() iterator creation | O(1) | O(1) |
| String join | O(L+m) | O(L) output* |
| String reverse slicing | O(n) | O(n) |
| Heap root lookup | O(1) | O(1) |
| Heap insertion/replacement | O(log(h+1)) | O(1) working space |
| Generator creation | O(1) | O(1) |

Here L is total constructed string length and m is the number of strings being joined.

\* Additional temporary storage depends on the supplied iterable.

### Important principles

- Capacity is not operation frequency.
- Lazy iteration does not materialise an entire collection.
- String slicing generally creates a new string, not a view.
- Strings are immutable.
- Peak memory is different from cumulative allocations.
- One returned object does not imply constant output space.

## 10. Performance engineering

Algorithmic complexity describes how computational requirements grow as input size increases.

Actual latency also depends on:

- CPU performance.
- Available memory.
- Model size.
- Prompt and output token counts.
- Model initialisation.
- Hardware acceleration.
- Concurrent demand.

### Measure complete execution time

```bash
time python3 rag.py
```

| Metric | Meaning |
|---|---|
| real | Elapsed wall-clock time |
| user | CPU time in user-space execution |
| sys | CPU time in kernel-space execution |

### Measure an individual operation

```python
import time

start = time.perf_counter()

answer = generate_answer(prompt)

elapsed = time.perf_counter() - start

print(f"Generation latency: {elapsed:.3f} seconds")
```

### Performance measurement checklist

| Stage | Measured duration |
|---|---|
| Model initialisation | Pending |
| Document embedding | Pending |
| Query embedding | Pending |
| Semantic retrieval | Pending |
| Prompt augmentation | Pending |
| Answer generation | Pending |
| Complete application execution | Pending |

Measure before optimising.

Cold-start latency includes model and application initialisation. Warm-request latency measures subsequent queries after initialisation.

The first execution may also include model downloads.

## 11. System design and AWS architecture mapping

| Local implementation | AWS architecture example |
|---|---|
| Document collection | Amazon S3 |
| MiniLM | Amazon Titan Text Embeddings |
| In-memory vector dictionary | Amazon OpenSearch Serverless |
| Cosine similarity and heap | Vector search engine |
| Prompt construction | Bedrock Knowledge Bases orchestration |
| FLAN-T5 | Amazon Bedrock generative model |
| Planned Flask API | Application hosted on EC2 or containers |
| Planned JWT authentication | Amazon Cognito |
| Multiple application workers | EC2 Auto Scaling Group |
| Request distribution | Application Load Balancer |
| Application metrics | Amazon CloudWatch |

These are illustrative architecture mappings rather than exact feature equivalences.

### Scaling considerations

- Generate document embeddings before serving queries.
- Initialise expensive model objects once and reuse them.
- Separate document ingestion from online query processing.
- Use shared vector storage to avoid inconsistent document copies.
- Measure throughput and latency before introducing scaling mechanisms.
- REST APIs provide an interface; they do not independently increase processing capacity.
- Database scaling requires technology-aware replication and consistency management.

## 12. Python and LeetCode exercises

Exercises are maintained separately from RAG application logic.

| Exercise | Skills developed | Status |
|---|---|---|
| Kth Largest Element | Heap, enumerate, bounded storage | Implemented |
| Valid Palindrome | Strings, lists, filtering, slicing | Implemented |
| Two Sum | Dictionaries and lookup | Planned |
| Valid Parentheses | Stack | Planned |
| Reverse Linked List | Object references and classes | Planned |
| Sliding Window | Indexing and collections | Planned |

The purpose is to transfer programming knowledge between practical engineering projects and coding interview problems.

## 13. Engineering trade-offs

- Dictionary indexing trades additional memory and preprocessing for faster repeated retrieval.
- Shared object references avoid unnecessary document duplication.
- String splitting introduces additional memory allocation.
- Accumulating strings in a list and using join provides predictable performance compared with repeated concatenation.
- Generators avoid materialising all similarity scores.
- Bounded heaps reduce ranking memory requirements.
- Local models avoid paid inference API calls but consume local computational resources.
- Small generative models may have limited answer quality.
- Shared vector storage introduces network and operational dependencies.

## 14. Running the application

The application uses Python 3.10+ syntax. Installed machine learning dependencies may impose a higher minimum Python version.

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

python3 rag.py
```

To record installed dependencies:

```bash
pip freeze > requirements.txt
```

Model weights may be downloaded on the first execution.

No paid AWS resources are required for the current local experiment.

The requirements file reflects the development environment and may contain platform-specific dependencies.

## 15. Validation

- Initial document operations checked against 15 assertions covering lookup, filtering, indexing, reference integrity and chunking edge cases.
- Cosine similarity and Top-K algorithms previously tested with synthetic vectors.
- Real semantic retrieval successfully returned the expected payment-status document.
- Complete generation verification pending.
- Grounded answer quality and insufficient-context behaviour pending.
- Performance benchmarking pending.
- Automated application test suite not yet committed.

## 16. Learning roadmap

### RAG foundations

- [x] Document representation and metadata
- [x] Document retrieval and indexing
- [x] Standalone document chunking
- [x] Real embeddings
- [x] Cosine similarity
- [x] Top-K retrieval
- [x] Context assembly
- [x] Prompt construction
- [ ] Complete and verify LLM integration
- [ ] Performance instrumentation
- [ ] Grounded answer evaluation

### Application engineering

- [ ] Flask REST API
- [ ] Request validation
- [ ] JWT authentication
- [ ] Document-level authorisation
- [ ] Automated unit and integration tests
- [ ] Persistent vector storage
- [ ] GraphQL comparison experiment
- [ ] Selected design patterns where justified

## 17. Limitations

This is an educational implementation using synthetic data, not a production RAG system.

- Token-aware chunking is not implemented.
- Current embeddings represent short whole documents rather than chunks.
- Vector storage is in memory.
- Document embeddings are regenerated at application startup.
- Access-control enforcement during retrieval is incomplete.
- Prompt instructions cannot guarantee factual or secure responses.
- Generation quality and latency have not yet been fully verified.
- Production scalability, security and observability require further engineering.

## 18. Learning philosophy

Understand the problem, identify the input and output, implement the smallest useful solution, measure the results and progressively improve the architecture.

Build transferable engineering knowledge rather than memorising product names or library APIs.


### Initial Performance Baseline — 5 December 2026

Environment: Local Python application running under WSL with approximately 3.52 GiB of visible memory.

| Metric | Observed value |
|---|---:|
| End-to-end elapsed time | 20.805 seconds |
| User CPU time | 11.402 seconds |
| System CPU time | 10.425 seconds |
| Observed resident process memory | 1.2 GiB |
| Observed process CPU utilisation | Up to 119% |
| Observed swap usage | 0 MiB |

The measurements include application execution and model initialisation. Individual stage durations have not yet been measured.

Next objective: Instrument each pipeline stage using Python's time.perf_counter() and compare startup latency with subsequent query-processing latency.

Engineering principle: Measure before optimising.