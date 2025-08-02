import os
import json
import logging
from typing import Dict, List, Any, Optional, Type, Union
from datetime import datetime

# Try to load .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception as e:
    print(f"Warning: Could not load .env file: {e}")
    print("Please set OPENAI_API_KEY environment variable manually")

from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests
import pickle
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Define input schema for tools - Updated to handle both string and dict inputs
class FlexibleToolInputSchema(BaseModel):
    """Flexible input schema that accepts both strings and dicts"""
    query: Union[str, Dict[str, Any]] = Field(..., description="The search query or input text")


# Defensive query normalization helper - Enhanced version
def normalize_query(query: Any) -> str:
    """Normalize various query formats to a simple string"""
    if query is None:
        return ""
    
    if isinstance(query, str):
        return query.strip()
    
    if isinstance(query, dict):
        # Handle nested query structures
        if 'query' in query:
            return normalize_query(query['query'])
        
        # Try common formats produced by LLMs
        for key in ["description", "value", "text", "content", "input"]:
            if key in query:
                value = query[key]
                if isinstance(value, str):
                    return value.strip()
                elif isinstance(value, dict) and 'description' in value:
                    return str(value['description']).strip()
        
        # If dict has only one key-value pair, use the value
        if len(query) == 1:
            return str(list(query.values())[0]).strip()
        
        # Direct fallback: string representation
        return json.dumps(query) if len(str(query)) < 200 else str(query)[:200]
    
    # Handle BaseModel instances
    if hasattr(query, 'dict'):
        return normalize_query(query.dict())
    
    # Fallback for other types
    return str(query).strip()


# Custom Tool Implementation using BaseTool with robust schema handling
class AcademicPaperExtractor(BaseTool):
    """Custom tool for extracting and analyzing academic papers from arXiv"""
    name: str = "Academic Paper Extractor"
    description: str = (
        "Extracts metadata and key information from academic papers using arXiv API. "
        "Input should be a search query string."
    )
    args_schema: Type[BaseModel] = FlexibleToolInputSchema

    def _run(self, query: Union[str, Dict[str, Any]]) -> str:
        """Execute the academic paper extraction"""
        try:
            # Defensive: normalize query
            query_str = normalize_query(query)
            logger.info(f"Academic search for: {query_str}")
            
            # Search arXiv API
            base_url = "http://export.arxiv.org/api/query?"
            search_query = f"search_query=all:{query_str}&max_results=5"
            response = requests.get(base_url + search_query, timeout=10)

            if response.status_code != 200:
                return f"Error accessing arXiv API: {response.status_code}"

            from xml.etree import ElementTree
            root = ElementTree.fromstring(response.content)

            papers = []
            ns = {'atom': 'http://www.w3.org/2005/Atom'}
            
            for entry in root.findall('atom:entry', ns):
                title_elem = entry.find('atom:title', ns)
                summary_elem = entry.find('atom:summary', ns)
                published_elem = entry.find('atom:published', ns)
                link_elem = entry.find('atom:id', ns)

                if title_elem is not None and summary_elem is not None:
                    title = title_elem.text.strip().replace('\n', ' ')
                    summary = summary_elem.text.strip().replace('\n', ' ')
                    
                    authors = []
                    for author in entry.findall('atom:author', ns):
                        name_elem = author.find('atom:name', ns)
                        if name_elem is not None:
                            authors.append(name_elem.text.strip())
                    
                    published = published_elem.text if published_elem is not None else 'Unknown'
                    link = link_elem.text if link_elem is not None else 'No link'

                    papers.append({
                        'title': title,
                        'authors': authors,
                        'summary': summary[:500] + '...' if len(summary) > 500 else summary,
                        'published': published,
                        'link': link
                    })

            if not papers:
                return f"No academic papers found for query: {query_str}"

            result = f"Found {len(papers)} academic papers for '{query_str}':\n\n"
            for i, paper in enumerate(papers, 1):
                result += f"{i}. Title: {paper['title']}\n"
                result += f"   Authors: {', '.join(paper['authors'][:3])}"
                if len(paper['authors']) > 3:
                    result += f" et al."
                result += f"\n   Published: {paper['published'][:10]}\n"
                result += f"   Summary: {paper['summary']}\n"
                result += f"   Link: {paper['link']}\n\n"

            return result

        except Exception as e:
            logger.error(f"Error in AcademicPaperExtractor: {str(e)}")
            return f"Error extracting academic papers: {str(e)}"


class DuckDuckGoSearchTool(BaseTool):
    """Wrapper for DuckDuckGo search to make it compatible with CrewAI"""
    name: str = "DuckDuckGo Search"
    description: str = "Search the web using DuckDuckGo search engine. Input should be a search query string."
    args_schema: Type[BaseModel] = FlexibleToolInputSchema

    def _run(self, query: Union[str, Dict[str, Any]]) -> str:
        """Execute the search"""
        try:
            query_str = normalize_query(query)
            logger.info(f"DuckDuckGo search for: {query_str}")
            
            from langchain_community.tools import DuckDuckGoSearchRun
            search = DuckDuckGoSearchRun()
            results = search.run(query_str)
            
            if not results or results.strip() == "":
                return f"No search results found for: {query_str}"
                
            return f"Search results for '{query_str}':\n{results}"
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return f"Search error: {str(e)}"


class WikipediaTool(BaseTool):
    """Wrapper for Wikipedia to make it compatible with CrewAI"""
    name: str = "Wikipedia Search"
    description: str = "Search and retrieve information from Wikipedia. Input should be a search query string."
    args_schema: Type[BaseModel] = FlexibleToolInputSchema

    def _run(self, query: Union[str, Dict[str, Any]]) -> str:
        """Execute the Wikipedia search"""
        try:
            query_str = normalize_query(query)
            logger.info(f"Wikipedia search for: {query_str}")
            
            from langchain_community.utilities import WikipediaAPIWrapper
            from langchain_community.tools import WikipediaQueryRun
            
            wikipedia = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
            wiki = WikipediaQueryRun(api_wrapper=wikipedia)
            results = wiki.run(query_str)
            
            if not results or results.strip() == "":
                return f"No Wikipedia results found for: {query_str}"
                
            return f"Wikipedia information for '{query_str}':\n{results}"
            
        except Exception as e:
            logger.error(f"Wikipedia error: {e}")
            return f"Wikipedia search error: {str(e)}"


# Memory System for Agents
class AgentMemory:
    """Simple memory system for maintaining context across agent interactions"""

    def __init__(self, cache_dir: str = "./agent_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.short_term_memory = {}
        self.long_term_memory = self._load_long_term_memory()

    def _load_long_term_memory(self) -> Dict:
        """Load persistent memory from disk"""
        memory_file = self.cache_dir / "long_term_memory.pkl"
        if memory_file.exists():
            try:
                with open(memory_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.error(f"Error loading memory: {e}")
                return {}
        return {}

    def save_long_term_memory(self):
        """Save persistent memory to disk"""
        try:
            memory_file = self.cache_dir / "long_term_memory.pkl"
            with open(memory_file, 'wb') as f:
                pickle.dump(self.long_term_memory, f)
        except Exception as e:
            logger.error(f"Error saving memory: {e}")

    def add_to_short_term(self, key: str, value: Any):
        """Add information to short-term memory"""
        self.short_term_memory[key] = {
            'value': value,
            'timestamp': datetime.now().isoformat()
        }

    def add_to_long_term(self, key: str, value: Any):
        """Add information to long-term memory"""
        self.long_term_memory[key] = {
            'value': value,
            'timestamp': datetime.now().isoformat()
        }
        self.save_long_term_memory()

    def get_context(self) -> Dict:
        """Get current context from memory"""
        return {
            'short_term': self.short_term_memory,
            'long_term': list(self.long_term_memory.keys())[-10:]  # Last 10 items
        }


# Initialize memory system
memory = AgentMemory()


# Initialize tools with error handling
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

# Always add our custom tool
academic_tool = AcademicPaperExtractor()
tools_list.append(academic_tool)
print("✓ Academic paper extractor tool loaded")


# Create agents WITHOUT delegation capability to avoid the validation errors
# We'll handle coordination through tasks instead
controller_agent = Agent(
    role='Research Controller',
    goal='Orchestrate and manage the research process by creating comprehensive research plans',
    backstory="""You are an experienced research coordinator who excels at breaking down 
    complex research questions into manageable components. You create detailed research 
    plans and synthesize findings into comprehensive insights. You work by creating 
    structured plans that guide the research process.""",
    verbose=True,
    allow_delegation=False,  # Disabled to avoid validation errors
    max_iter=3
)

research_agent = Agent(
    role='Information Researcher',
    goal='Gather comprehensive and accurate information from various sources using available tools',
    backstory="""You are a meticulous researcher with expertise in finding and validating 
    information from multiple sources. You excel at using search tools, academic databases,
    and reference materials to gather relevant data. You always cite your sources and 
    distinguish reliable information from questionable content.""",
    verbose=True,
    tools=tools_list,
    allow_delegation=False,
    max_iter=5
)

analysis_agent = Agent(
    role='Research Analyst',
    goal='Analyze and synthesize research findings into actionable insights',
    backstory="""You are an expert analyst who can identify patterns, connections, and 
    insights from complex information. You excel at critical thinking and presenting 
    findings in a clear, structured manner. You transform raw research data into 
    meaningful conclusions.""",
    verbose=True,
    allow_delegation=False,
    max_iter=3
)

fact_checker_agent = Agent(
    role='Fact Checker',
    goal='Verify the accuracy and reliability of research findings',
    backstory="""You are a detail-oriented fact checker who ensures all information is 
    accurate and properly sourced. You identify potential biases, contradictions, and 
    verify claims against multiple sources. You use available tools to cross-reference 
    information.""",
    verbose=True,
    tools=[t for t in [search_tool, wiki_tool] if t is not None],
    allow_delegation=False,
    max_iter=3
)


class ResearchRequest(BaseModel):
    """Model for research requests"""
    topic: str = Field(..., description="The research topic or question")
    depth: str = Field(default="moderate", description="Research depth: quick, moderate, or comprehensive")
    focus_areas: Optional[List[str]] = Field(default=None, description="Specific areas to focus on")


def create_research_tasks(request: ResearchRequest) -> List[Task]:
    """Create tasks based on the research request - simplified without delegation"""

    planning_task = Task(
        description=f"""
        Create a comprehensive research plan for the topic: '{request.topic}'
        
        Break down the topic into 3-5 key subtopics or research questions, considering:
        - Current applications and technologies
        - Benefits and challenges
        - Future trends and developments
        - Ethical considerations
        - Real-world implementations
        
        Research parameters:
        - Depth: {request.depth}
        - Focus areas: {', '.join(request.focus_areas) if request.focus_areas else 'General coverage'}
        
        Provide a structured plan with:
        1. Key research questions
        2. Types of information needed
        3. Suggested search strategies
        4. Expected outcomes
        """,
        agent=controller_agent,
        expected_output="A detailed research plan with subtopics, research strategies, and expected outcomes"
    )

    research_task = Task(
        description=f"""
        Conduct comprehensive research on: '{request.topic}'
        
        Focus areas: {', '.join(request.focus_areas) if request.focus_areas else 'All relevant aspects'}
        
        Use ALL available tools to gather information:
        1. DuckDuckGo Search - for current news, articles, and general information
        2. Academic Paper Extractor - for scholarly research and technical papers
        3. Wikipedia Search - for background information and established facts
        
        For each source found:
        - Note the source type and publication date
        - Extract key findings and insights
        - Identify relevant quotes or statistics
        - Assess the credibility of the source
        
        Compile findings in a structured format with clear citations.
        """,
        agent=research_agent,
        expected_output="Comprehensive research findings from multiple sources with proper citations",
        context=[planning_task]  # Use the planning task output as context
    )

    analysis_task = Task(
        description=f"""
        Analyze the research findings for '{request.topic}' and create a detailed synthesis.
        
        Your analysis should:
        1. Identify major themes and patterns across all sources
        2. Extract the most significant insights and findings
        3. Note any contradictions or disagreements between sources
        4. Connect related information to form coherent conclusions
        5. Highlight knowledge gaps or areas needing more research
        6. Provide actionable insights based on the research
        
        Structure your analysis with:
        - Executive summary of key findings
        - Detailed analysis by theme
        - Implications and recommendations
        - Areas for future research
        """,
        agent=analysis_agent,
        expected_output="Comprehensive analysis with themes, insights, and recommendations",
        context=[research_task]  # Use the research task output as context
    )

    fact_check_task = Task(
        description=f"""
        Verify the accuracy of key claims and findings about '{request.topic}'.
        
        Focus on:
        1. Statistical claims and numerical data
        2. Key technological or scientific assertions
        3. Claims about benefits or risks
        4. Predictions about future developments
        
        For each claim:
        - Use available tools to find corroborating sources
        - Check for consistency across different sources
        - Note confidence level (High/Medium/Low)
        - Flag any unverified or disputed information
        
        Provide a verification report organized by claim type.
        """,
        agent=fact_checker_agent,
        expected_output="Fact-checking report with verification status and confidence levels",
        context=[research_task]  # Use the research task output as context
    )

    compilation_task = Task(
        description=f"""
        Create the final comprehensive research report for '{request.topic}'.
        
        Integrate all previous findings to create a professional report with:
        
        1. Executive Summary (3-5 key takeaways)
        2. Introduction
           - Background on the topic
           - Scope and focus areas
        3. Main Findings
           - Organized by theme from the analysis
           - Include verified facts and statistics
        4. Critical Analysis
           - Strengths and weaknesses
           - Opportunities and challenges
        5. Recommendations
           - Practical applications
           - Future considerations
        6. Conclusion
        7. References (list all sources used)
        
        Ensure the report is clear, well-structured, and actionable.
        """,
        agent=controller_agent,
        expected_output="Professional research report with all sections complete",
        context=[planning_task, research_task, analysis_task, fact_check_task]  # Use all previous outputs
    )

    return [planning_task, research_task, analysis_task, fact_check_task, compilation_task]


class ResearchAssistantSystem:
    """Main system class for the Research Assistant"""

    def __init__(self):
        self.memory = memory
        self.crew = None
        self.last_result = None

    def process_request(self, request: ResearchRequest) -> Dict[str, Any]:
        """Process a research request"""
        try:
            logger.info(f"Processing research request: {request.topic}")
            
            # Add to memory
            self.memory.add_to_short_term("current_topic", request.topic)
            self.memory.add_to_short_term("focus_areas", request.focus_areas)

            # Create tasks
            tasks = create_research_tasks(request)

            # Create crew with sequential process
            self.crew = Crew(
                agents=[controller_agent, research_agent, analysis_agent, fact_checker_agent],
                tasks=tasks,
                verbose=True,
                process=Process.sequential,
                max_rpm=10,  # Reasonable rate limit
                memory=True  # Enable crew memory
            )

            # Execute research
            result = self.crew.kickoff()

            # Store in memory
            self.memory.add_to_long_term(
                f"research_{request.topic.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                {
                    'topic': request.topic,
                    'result': str(result),
                    'timestamp': datetime.now().isoformat()
                }
            )

            self.last_result = result

            return {
                'success': True,
                'result': str(result),
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Error processing request: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def get_research_history(self) -> List[Dict]:
        """Get history of research conducted"""
        history = []
        for key, value in self.memory.long_term_memory.items():
            if key.startswith('research_'):
                history.append({
                    'key': key,
                    'topic': value['value'].get('topic', 'Unknown'),
                    'timestamp': value['value'].get('timestamp', 'Unknown')
                })
        return sorted(history, key=lambda x: x['timestamp'], reverse=True)


# Example usage
if __name__ == "__main__":
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ No OPENAI_API_KEY found!")
        print("Please set OPENAI_API_KEY=your_key_here in your .env file")
        exit(1)

    print("✅ OpenAI API key loaded")
    print("="*60)

    # Initialize the system
    system = ResearchAssistantSystem()

    # Example research request
    request = ResearchRequest(
        topic="artificial intelligence in healthcare",
        depth="moderate",
        focus_areas=["diagnosis", "treatment planning"]
    )

    # Process the request
    print("Starting Research Assistant System...")
    print(f"Topic: {request.topic}")
    print(f"Depth: {request.depth}")
    print(f"Focus areas: {request.focus_areas}")
    print("-" * 60)

    result = system.process_request(request)

    if result['success']:
        print("\n" + "="*60)
        print("✅ RESEARCH COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(result['result'])
    else:
        print(f"\n❌ Error: {result['error']}")

    # Show research history
    print("\n" + "="*60)
    print("RESEARCH HISTORY")
    print("="*60)
    history = system.get_research_history()
    for item in history[:5]:
        print(f"- {item['topic']} ({item['timestamp']})")