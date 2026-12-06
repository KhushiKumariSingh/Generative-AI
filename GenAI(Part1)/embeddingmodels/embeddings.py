from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
texts = [
    "Hello this is Khushi Singh",
    "You are going to learn GenAI",
    "This is a test sentence for embeddings",
]

vectors = embeddings.embed_documents(texts)

print(vectors)
print(len(vectors))