import os
import sys
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from mcp.client.stdio import stdio_client
from mcp import ClientSession, StdioServerParameters


# Load environment variables and initialize Groq client
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Make RAG module importable
sys.path.append(str(Path(__file__).resolve().parents[1] / "rag-agent"))
from rag_agent import rag_search

# MCP Tool Agent configuration
TOOL_AGENT = StdioServerParameters(
    command="python",
    args=["../tool-agent/server.py"],
)

# Simple in-session user memory
user_memory = {
    "name": None,
    "education": None,
}


def store_user_info(query: str):
    q = query.lower()

    if q.startswith("i am "):
        user_memory["name"] = query[5:].strip().title()
        return f"Nice to meet you, {user_memory['name']}  I’ll remember your name."

    if "i studied" in q or "i completed" in q:
        user_memory["education"] = q.split("studied")[-1].strip()
        return "Got it  I’ll remember your education."

    return None


def recall_user_info(query: str):
    q = query.lower()

    if "my name" in q:
        if user_memory["name"]:
            return f" Your name is {user_memory['name']}."
        return "I don’t know your name yet. You can tell me by saying *I am …*"

    if "what did i study" in q or "my education" in q:
        if user_memory["education"]:
            return f"📘 You studied {user_memory['education']}."
        return "I don’t know your education yet. You can tell me by saying *I studied …*"

    return None


def agent_capabilities() -> str:
    return (
        " Here’s what I can do:\n\n"
        " Knowledge & Policies (RAG Agent):\n"
        "- Attendance, exam rules, condonation policy\n"
        "- Code of conduct and IT usage rules\n"
        "- Grievance and support information\n\n"
        "🛠 Real-time & Actions (Tool Agent):\n"
        "- Fetch real-time weather information\n"
        "- Utility tasks like vowel counting\n\n"
        " Agent Features:\n"
        "- Intelligent routing using LLM\n"
        "- Remembers basic information you share\n"
        "- Friendly, conversational responses\n"
    )


def decide_agent_llm(query: str) -> str:
    prompt = f"""
Classify the user query into one category:
- TOOL : weather, vowels, calculations
- RAG  : policies, rules, attendance, documents

Query: "{query}"

Respond with only TOOL or RAG.
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip().upper()


async def call_tool_agent(query: str) -> str:
    async with stdio_client(TOOL_AGENT) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            q = query.lower()

            if "weather" in q:
                city = q.replace("weather in", "").strip()
                result = await session.call_tool(
                    "get_weather", {"input": {"city": city}}
                )
            else:
                word = (
                    q.replace("vowels", "")
                     .replace("vowel", "")
                     .replace("in", "")
                     .strip()
                )
                result = await session.call_tool(
                    "count_vowels", {"input": {"text": word}}
                )

            return "\n".join(c.text for c in result.content)


async def main():
    print(" Hello! I’m your AI Coordinator Agent.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() == "exit":
            print("\n Goodbye! ")
            break

        #  Store user information first
        memory_response = store_user_info(query)
        if memory_response:
            print("\n Agent:", memory_response)
            continue

        #  Recall user information
        recall_response = recall_user_info(query)
        if recall_response:
            print("\n Agent:", recall_response)
            continue

        #  Capability awareness
        if query.lower() in ["what can you do", "what can you do?", "help", "capabilities"]:
            print("\n Agent:\n")
            print(agent_capabilities())
            continue

        #  LLM-based routing
        agent_type = decide_agent_llm(query)

        if agent_type == "TOOL":
            response = await call_tool_agent(query)
            print("\n Sure! Here’s the information you asked for:\n")
            print(response)
        else:
            response = rag_search(query)
            print("\n Here’s what I found for you :\n")
            print(response)


if __name__ == "__main__":
    asyncio.run(main())
