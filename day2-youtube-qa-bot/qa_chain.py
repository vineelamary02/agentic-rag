# qa_chain.py
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from loader import get_transcript

load_dotenv()

EMBED_MODEL = "all-MiniLM-L6-v2"

def build_qa_chain(video_urls: list[str]):
    # Step 1: Load transcripts from all videos
    all_docs = []
    for url in video_urls:
        docs = get_transcript(url)
        all_docs.extend(docs)
    print(f"\nTotal chunks across all videos: {len(all_docs)}")

    # Step 2: Embed and store in ChromaDB in-memory
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Step 3: LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY")
    )

    # Step 4: Prompt
    prompt = PromptTemplate.from_template("""You are a helpful assistant that answers questions about YouTube videos.
Use the transcript excerpts below to answer the question.
Always mention the timestamp where the answer can be found.
If the answer is not in the transcript, say "I couldn't find that in the video."

Transcript excerpts:
{context}

Question: {question}

Answer (include timestamps):""")

    # Step 5: Build chain using modern LCEL syntax
    def format_docs(docs):
        return "\n\n".join([
            f"[{doc.metadata['timestamp']}] {doc.page_content}"
            for doc in docs
        ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

def ask(chain, retriever, question: str) -> dict:
    answer = chain.invoke(question)

    # Get source documents separately for timestamps
    source_docs = retriever.invoke(question)

    sources = []
    seen = set()
    for doc in source_docs:
        ts = doc.metadata["timestamp"]
        url = doc.metadata["timestamp_url"]
        if ts not in seen:
            seen.add(ts)
            sources.append({"timestamp": ts, "url": url})

    sources.sort(key=lambda x: x["timestamp"])

    return {
        "answer": answer,
        "sources": sources
    }

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=aircAruvnKk"
    print("Building QA chain...")
    chain, retriever = build_qa_chain([url])

    print("\nAsking a question...\n")
    result = ask(chain, retriever, "What is a neural network?")

    print(f"Answer:\n{result['answer']}")
    print(f"\nSources (timestamps):")
    for s in result["sources"]:
        print(f"  {s['timestamp']} → {s['url']}")