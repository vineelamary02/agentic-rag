# tools.py
from langchain.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun

CHROMA_PATH = "chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Load the vector store once (reused across tool calls)
def load_retriever():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})

retriever = load_retriever()

@tool
def retrieve_from_docs(query: str) -> str:
    """Search the local document knowledge base for information.
    Use this tool first whenever the user asks a question."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant documents found."
    results = []
    for i, doc in enumerate(docs):
        results.append(f"[Chunk {i+1}]:\n{doc.page_content}")
    return "\n\n".join(results)

@tool
def search_web(query: str) -> str:
    """Search the web for current or additional information
    when the local documents don't have enough context."""
    search = DuckDuckGoSearchRun()
    result = search.run(query)
    return result

# Export tools as a list for the agent
tools = [retrieve_from_docs, search_web]

if __name__ == "__main__":
    print("Testing retriever...")
    print(retrieve_from_docs.invoke("What is RAG?"))
    print("\nTesting web search...")
    print(search_web.invoke("What is LangChain?"))