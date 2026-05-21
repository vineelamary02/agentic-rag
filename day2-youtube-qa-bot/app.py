# app.py
import streamlit as st
from qa_chain import build_qa_chain, ask

st.set_page_config(
    page_title="YouTube Q&A Bot",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 YouTube Q&A Bot")
st.caption("Ask anything about any YouTube video")

# Session state to persist chain across questions
if "chain" not in st.session_state:
    st.session_state.chain = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "loaded_urls" not in st.session_state:
    st.session_state.loaded_urls = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar for loading videos
with st.sidebar:
    st.header("📺 Load Videos")
    st.caption("Paste one YouTube URL per line")

    urls_input = st.text_area(
        "YouTube URLs",
        placeholder="https://www.youtube.com/watch?v=...",
        height=150
    )

    if st.button("Load Videos", type="primary"):
        urls = [u.strip() for u in urls_input.strip().split("\n") if u.strip()]
        if not urls:
            st.error("Please enter at least one YouTube URL")
        else:
            with st.spinner("Fetching transcripts and building knowledge base..."):
                try:
                    chain, retriever = build_qa_chain(urls)
                    st.session_state.chain = chain
                    st.session_state.retriever = retriever
                    st.session_state.loaded_urls = urls
                    st.session_state.chat_history = []
                    st.success(f"Loaded {len(urls)} video(s) successfully!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    # Show loaded videos
    if st.session_state.loaded_urls:
        st.divider()
        st.caption("Loaded videos:")
        for url in st.session_state.loaded_urls:
            st.markdown(f"- [Video]({url})")

# Main chat area
if st.session_state.chain is None:
    st.info("👈 Paste a YouTube URL in the sidebar and click Load Videos to get started!")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander("📍 Jump to timestamps"):
                    for s in msg["sources"]:
                        st.markdown(f"[{s['timestamp']}]({s['url']})")

    # Question input
    question = st.chat_input("Ask anything about the video...")

    if question:
        # Show user message
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = ask(
                    st.session_state.chain,
                    st.session_state.retriever,
                    question
                )
            st.write(result["answer"])
            if result["sources"]:
                with st.expander("📍 Jump to timestamps"):
                    for s in result["sources"]:
                        st.markdown(f"[{s['timestamp']}]({s['url']})")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })