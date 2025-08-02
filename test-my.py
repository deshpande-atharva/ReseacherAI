# main_test.py - Test the Research Assistant with OpenAI
import os
from dotenv import load_dotenv
from main import ResearchAssistantSystem, ResearchRequest

# Load environment variables
load_dotenv()

# Check for OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    print("❌ OPENAI_API_KEY not found!")
    print("\nPlease add to your .env file:")
    print("OPENAI_API_KEY=sk-...")
    exit(1)

print("✅ OpenAI API key loaded")
print("="*60)

# Initialize the system
system = ResearchAssistantSystem()

# Create a test research request
request = ResearchRequest(
    topic="artificial intelligence in healthcare",
    depth="moderate",  # Start with moderate for testing
    focus_areas=["diagnosis", "treatment planning"]
)

# Process the request
print("Starting Research Assistant System with OpenAI...")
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
    print(f"- {item['topic']} ({item['timestamp']})")# main_test.py - Test the Research Assistant with OpenAI
import os
from dotenv import load_dotenv
from main import ResearchAssistantSystem, ResearchRequest

# Load environment variables
load_dotenv()

# Check for OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    print("❌ OPENAI_API_KEY not found!")
    print("\nPlease add to your .env file:")
    print("OPENAI_API_KEY=sk-...")
    exit(1)

print("✅ OpenAI API key loaded")
print("="*60)

# Initialize the system
system = ResearchAssistantSystem()

# Create a test research request
request = ResearchRequest(
    topic="artificial intelligence in healthcare",
    depth="moderate",  # Start with moderate for testing
    focus_areas=["diagnosis", "treatment planning"]
)

# Process the request
print("Starting Research Assistant System with OpenAI...")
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