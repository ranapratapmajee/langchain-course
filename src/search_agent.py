import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


# Setup
load_dotenv(override=True)
model = os.getenv("MODEL_OLLAMA")
tavily_search = TavilySearch()
llm_ollama = ChatOllama(temperature=0, model=model)
llm_gemini = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")
tools = [tavily_search]

agent = create_agent(model=llm_gemini, tools=tools)


def main():
    print("Searching for AI Engineer roles in India...")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content=(
                    "Find AI Engineer roles in India and provide the top 5 results with job title, company name, location, and a brief description. Use the Tavily Search tool to get the most relevant and up-to-date job listings."
                )
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
