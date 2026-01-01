import dotenv
import os
from mem0 import Memory

# from langchain_community.vectorstores import VectorStore
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

dotenv.load_dotenv()

# https://github.com/mem0ai/mem0/blob/main/mem0/configs/llms/openai.py#L6
llm = {
    "provider": "openai",
    "config": {
        "model": os.environ["OPENAI_MODEL"],
        "temperature": 0.1,
        "api_key": os.environ["OPENAI_API_KEY"],
        "openai_base_url": os.environ["OPENAI_API_BASE_URL"],
    },
}


embedding_model_name = "sentence-transformers/all-mpnet-base-v2"
# model_name='BAAI/bge-small-en-v1.5'
embedding = HuggingFaceEmbeddings(model_name=embedding_model_name)

vector_store = {
    "provider": "langchain",
    "config": {
        "client": Chroma(
            collection_name="mem0",
            embedding_function=embedding,
            persist_directory="./chroma",  # Where to save data locally, remove if not necessary
        )
    },
}

config = {
    "vector_store": vector_store,
    "llm": llm,
    "embedder": {
        "provider": "huggingface",
        "config": {"model": embedding_model_name},
    },
}

m = Memory.from_config(config)

messages = [
    {"role": "user", "content": "Hi, I'm Alex. I love basketball and gaming."},
    {"role": "assistant", "content": "Hey Alex! I'll remember your interests."},
]
m.add(messages, user_id="alex")

# results = m.search("What do you know about me?", filters={"user_id": "alex"})
results = m.search("What do you know about me?", user_id="alex")
print(results)
