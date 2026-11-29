# RAG Learning — Python and Generative AI Foundations

## Overview

An incremental, hands-on learning project exploring Retrieval-Augmented Generation (RAG), Python data structures, algorithm efficiency and cloud AI architecture using a fictional insurance claims knowledge base.

The project focuses on understanding the underlying engineering concepts before integrating managed AI services such as Amazon Bedrock.

## Current implementation

- Document representation using Python lists and dictionaries.
- Document metadata, versioning and access classification.
- Document retrieval through sequential search.
- Hash-based document indexing.
- Metadata-based public document filtering.
- Non-overlapping, word-based document chunking.
- Input validation and residual chunk handling.

## Time and space complexity

| Operation | Time complexity | Auxiliary space | Output space |
|---|---|---|---|
| Sequential document lookup | O(n) worst case | O(1) | O(1) |
| Public document filtering | O(n) | O(1) | O(n) worst case |
| Build dictionary index | O(n) average | O(1) | O(n) |
| Indexed document lookup | O(1) average | O(1) | O(1) |
| Document chunking | O(L) | O(L) | O(L) |

Where n is the number of documents and L is the input text length. Auxiliary space excludes returned output. Hash operations assume average-case behaviour.

## Engineering trade-offs

- Dictionary indexing trades additional memory and preprocessing for faster repeated retrieval.
- Shared object references avoid unnecessary document duplication.
- String splitting introduces additional memory allocation.
- Accumulating words in a list and using join() provides more predictable performance than repeated string concatenation.

## Running the application

Requires Python 3.10 or later.

```bash
python3 rag.py
```

No external dependencies or AWS resources are required at this stage.

## Validation

Function behaviour checked against 15 assertions covering document retrieval, filtering, indexing, reference integrity and chunking edge cases.

Automated test files are not yet included in the repository.

## Learning roadmap

- [x] Document representation and metadata
- [x] Document retrieval and indexing
- [x] Document chunking
- [ ] Embeddings
- [ ] Cosine similarity
- [ ] Top-K retrieval
- [ ] Context assembly
- [ ] LLM integration

## Limitations

This is an educational implementation using synthetic data, not a production RAG system. Token-aware chunking, vector storage, semantic retrieval and access-control enforcement have not yet been implemented.
