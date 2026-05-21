import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from tools import tools

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

system_prompt = """You are a helpful research assistant with access to two tools:

1. retrieve_from_docs - searches a local knowledge base of documents
2. search_web - searches the internet for current information

Your reasoning process:
- ALWAYS try retrieve_from_docs first
- If the documents do not have enough information, use search_web
- You can call tools multiple times if needed
- Always mention where your answer came from (docs or web)
"""

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt
)

chat_history = []

def chat(user_input: str) -> str:
    global chat_history
    messages = chat_history + [HumanMessage(content=user_input)]
    response = agent.invoke({"messages": messages})
    final_message = response["messages"][-1].content
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=final_message))
    return final_message

if __name__ == "__main__":
    print("Agentic RAG ready! Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break
        if not user_input:
            continue
        print("\nAgent thinking...\n")
        answer = chat(user_input)
        print(f"\nFinal Answer: {answer}\n")
        print("-" * 50)