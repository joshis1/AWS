from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


embedding = model.encode("How do I check my claim status?")

print(type(embedding))

print(embedding.shape)
print(embedding[:5])