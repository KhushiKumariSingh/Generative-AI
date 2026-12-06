from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

texts =["Hello this is Khushi Singh, how are you?",
        "I am doing good, how about you?"
        ]

vectors = embedding.embed_documents(texts)
print(vectors)