# test_custom_tool.py - Test the Academic Paper Extractor
from main import AcademicPaperExtractor

print("Testing Academic Paper Extractor Tool...")
print("-" * 60)

# Create an instance of the tool
tool = AcademicPaperExtractor()

# Test with a query
query = "quantum computing"
print(f"Searching for: {query}")
print("-" * 60)

result = tool._run(query)
print(result)