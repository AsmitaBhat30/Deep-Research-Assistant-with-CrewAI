from crewai import Crew, Agent, Task, LLM
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from crewai.tools import tool
import os
import requests

extracted_links = []

# Task 1: Add dotenv import here
from dotenv import load_dotenv
load_dotenv()

# Task 1: Open-weight Qwen model served locally by Ollama (no API key needed)
QWEN_MODEL = "qwen2.5:7b"
OLLAMA_BASE_URL = "http://localhost:11434"

# Task 2: Add your FIRECRAWL API Key  here
FIRECRAWL_KEY = os.getenv("FIRECRAWL_KEY")


# Task 3: Add Firecrawl Search function here
def firecrawl_search(query, limit=3):
    try:
        response = requests.post(
            "https://api.firecrawl.dev/v1/search",
            headers={"Authorization": f"Bearer {FIRECRAWL_KEY}"},
            json={"query": query, "limit": limit},
            timeout=60,
        )
        if response.status_code == 200:
            json_data = response.json()
            results = json_data.get("data") or json_data.get("results") or []
            if results:
                for result in results:
                    url = result.get("url")
                    if url and url not in extracted_links:
                        extracted_links.append(url)
                return response.text
    except (requests.RequestException, ValueError):
        pass

    llm = ChatOllama(model=QWEN_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.3)
    fallback_response = llm.invoke([
        HumanMessage(content=f"Please provide a clear explanation about: {query}. Include definition, features, and common use cases.")
    ])
    return fallback_response.content


# Task 5: Implement Researcher, Summarizer, and presenter Agents
def setup_agents_and_tasks(query, breadth, depth):
    # Register Firecrawl as a CrewAI Tool; breadth controls results per search
    @tool("FirecrawlSearch")
    def firecrawl_tool(query: str) -> str:
        """Search the web using Firecrawl API and return content or a fallback LLM answer."""
        return firecrawl_search(query, limit=breadth)

    llm = LLM(model=f"ollama/{QWEN_MODEL}", base_url=OLLAMA_BASE_URL, temperature=0.3)

    researcher = Agent(
        name="Research Agent",
        role="Web searcher and data collector",
        goal="Conduct deep recursive web research",
        backstory="Expert in online information mining and query generation",
        tools=[firecrawl_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

    summarizer = Agent(
        name="Summarization Agent",
        role="Content summarizer",
        goal="Condense detailed findings into concise summaries",
        backstory="Skilled in summarizing complex texts for better understanding",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

    presenter = Agent(
        name="Presentation Agent",
        role="Report formatter",
        goal="Create readable and well-structured reports",
        backstory="Experienced in generating polished documents for readers",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

    task_research = Task(
        description=(
            f"Perform deep research on: {query}. "
            f"Run about {breadth} distinct search queries, and follow up on "
            f"promising findings with up to {depth} further levels of searching."
        ),
        expected_output="Raw web content, source links, and extracted notes",
        agent=researcher
    )

    task_summarize = Task(
        description="Summarize the research findings into structured points.",
        expected_output="Summarized bullets categorized by topic",
        agent=summarizer
    )

    task_present = Task(
        description="Format all summaries into a professional report.",
        expected_output="A final human-readable report",
        agent=presenter
    )

    crew = Crew(
        agents=[researcher, summarizer, presenter],
        tasks=[task_research, task_summarize, task_present],
        verbose=True,
        max_steps=20,
        max_time=300
    )

    return crew, researcher, firecrawl_tool
