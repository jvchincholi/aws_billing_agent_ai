import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from litellm import query

# 1. THE BRAIN (Using Ollama - Free Local LLM)
# Make sure Ollama is installed and running: https://ollama.com
# Run: ollama pull llama3.2 (or any other model)

llm = LLM(
    model="ollama/llama3.2",
    base_url="http://localhost:11434"
)

# 2. THE EYES (Search Tool)
@tool("get_agentic_ai_developer_info")
def search_tool(query: str):
    """Search the web for Agentic AI development best practices, tools, frameworks, and trends."""
    return DuckDuckGoSearchRun().run(query)

# 3. THE TEAM
researcher = Agent(
    role='Senior Research Analyst',
    goal='Uncover 2026 best practices for {topic}',
    backstory="""You are a technical analyst who specializes in Agentic AI development. 
    Use the 'get_agentic_ai_developer_info' tool to find information online.""",
    tools=[search_tool],
    llm=llm,
    verbose=True,
    allow_delegation=False
)

writer = Agent(
    role='Technical Content Strategist',
    goal='Create a Jira project brief for {topic}',
    backstory="""You turn research into actionable developer tasks.""",
    llm=llm,
    verbose=True
)

# 4. THE TASKS
task1 = Task(
    description="Analyze {topic} for 2026. Focus on cost-efficiency.",
    expected_output="A list of 3 key optimization strategies.",
    agent=researcher
)

task2 = Task(
    description="Convert research into a Jira-ready Markdown brief.",
    expected_output="A formatted txt document with bullet points.",
    agent=writer
)

# 5. THE OFFICE (The Crew)
# We set memory=False and cache=False to avoid OpenAI background calls
crew = Crew(
    agents=[researcher, writer],
    tasks=[task1, task2],
    process=Process.sequential,
    verbose=True,
    memory=False, 
    cache=False
)

print("## Starting the Agentic Workflow...")
result = crew.kickoff(inputs={'topic': 'Agentic AI Developer'})
print(result)