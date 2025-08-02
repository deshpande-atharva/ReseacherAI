# main_groq.py - Main file configured for Groq API
import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from main import (
    AcademicPaperExtractor, 
    DuckDuckGoSearchTool, 
    WikipediaTool,
    ResearchRequest,
    ResearchAssistantSystem
)

# Load environment variables
load_dotenv()

# Get API key from environment
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("❌ GROQ_API_KEY not found in .env file!")
    print("\nMake sure your .env file contains:")
    print("GROQ_API_KEY=your-key-here")
    exit(1)

print("✅ API key loaded from .env file")

# Setup Groq LLM with better parameters
llm = LLM(
    model="groq/llama3-8b-8192", 
    api_key=api_key,
    temperature=0.3  # Lower temperature for more consistent results
)

# Initialize tools
tools_list = []

try:
    search_tool = DuckDuckGoSearchTool()
    tools_list.append(search_tool)
    print("✓ DuckDuckGo search tool loaded")
except Exception as e:
    print(f"⚠ Could not load DuckDuckGo search tool: {e}")
    search_tool = None

try:
    wiki_tool = WikipediaTool()
    tools_list.append(wiki_tool)
    print("✓ Wikipedia tool loaded")
except Exception as e:
    print(f"⚠ Could not load Wikipedia tool: {e}")
    wiki_tool = None

academic_tool = AcademicPaperExtractor()
tools_list.append(academic_tool)
print("✓ Academic paper extractor tool loaded")

# Create agents with Groq LLM
controller_agent = Agent(
    role='Research Controller',
    goal='Orchestrate and manage the research process efficiently',
    backstory="""You are an experienced research coordinator who excels at breaking down 
    complex research questions into manageable tasks. You understand how to delegate work 
    to specialized agents and synthesize their findings into comprehensive insights.""",
    verbose=True,
    allow_delegation=True,
    llm=llm  # Use Groq LLM
)

research_agent = Agent(
    role='Information Researcher',
    goal='Gather comprehensive and accurate information from various sources',
    backstory="""You are a meticulous researcher with expertise in finding and validating 
    information from multiple sources. You excel at distinguishing reliable sources from 
    questionable ones and extracting key insights.""",
    verbose=True,
    tools=tools_list,
    llm=llm  # Use Groq LLM
)

analysis_agent = Agent(
    role='Research Analyst',
    goal='Analyze and synthesize research findings into actionable insights',
    backstory="""You are an expert analyst who can identify patterns, connections, and 
    insights from complex information. You excel at critical thinking and presenting 
    findings in a clear, structured manner.""",
    verbose=True,
    llm=llm  # Use Groq LLM
)

fact_checker_agent = Agent(
    role='Fact Checker',
    goal='Verify the accuracy and reliability of research findings',
    backstory="""You are a detail-oriented fact checker who ensures all information is 
    accurate and properly sourced. You identify potential biases, contradictions, and 
    verify claims against multiple sources.""",
    verbose=True,
    tools=[t for t in [search_tool, wiki_tool] if t is not None],
    llm=llm  # Use Groq LLM
)

# For quick testing, let's create a simple task
if __name__ == "__main__":
    # Simple test task
    simple_task = Task(
        description="Use the Academic Paper Extractor tool to find papers about quantum computing. Summarize what you find.",
        agent=research_agent,
        expected_output="Summary of quantum computing papers"
    )
    
    # Create crew with single task
    crew = Crew(
        agents=[research_agent],
        tasks=[simple_task],
        verbose=True
    )
    
    print("Starting research with FREE Groq API...")
    print("-" * 60)
    
    try:
        result = crew.kickoff()
        print("\nRESULT:")
        print("="*60)
        print(result)
        print("\n✅ SUCCESS! Your system is working with Groq!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        
    # Uncomment below to run the full research system
    """
    # Initialize the full system
    system = ResearchAssistantSystem()
    
    # Example research request
    request = ResearchRequest(
        topic="Latest advances in quantum computing and their practical applications",
        depth="moderate",  # Use moderate for testing
        focus_areas=["quantum algorithms", "hardware developments"]
    )
    
    # Process the request
    print("\nStarting full research assistant system...")
    print(f"Research topic: {request.topic}")
    print(f"Depth: {request.depth}")
    print(f"Focus areas: {request.focus_areas}")
    print("-" * 80)
    
    result = system.process_request(request)
    
    if result['success']:
        print("\n" + "="*80)
        print("RESEARCH COMPLETED SUCCESSFULLY")
        print("="*80)
        print(result['result'])
    else:
        print(f"\nError: {result['error']}")
    """