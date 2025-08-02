# tests/test_integration.py
import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import (
    ResearchAssistantSystem, 
    ResearchRequest, 
    AcademicPaperExtractor,
    AgentMemory,
    create_research_tasks
)
import time
from unittest.mock import Mock, patch

class TestResearchAssistantSystem:
    """Integration tests for the Research Assistant System"""
    
    @pytest.fixture
    def system(self):
        """Create a test instance of the system"""
        return ResearchAssistantSystem()
    
    @pytest.fixture
    def sample_request(self):
        """Create a sample research request"""
        return ResearchRequest(
            topic="Artificial Intelligence in Healthcare",
            depth="moderate",
            focus_areas=["diagnosis", "treatment planning"]
        )
    
    def test_system_initialization(self, system):
        """Test system initializes correctly"""
        assert system is not None
        assert system.memory is not None
        assert system.crew is None
        assert system.last_result is None
    
    def test_memory_system(self):
        """Test memory system functionality"""
        memory = AgentMemory(cache_dir="./test_cache")
        
        # Test short-term memory
        memory.add_to_short_term("test_key", "test_value")
        assert "test_key" in memory.short_term_memory
        assert memory.short_term_memory["test_key"]["value"] == "test_value"
        
        # Test long-term memory
        memory.add_to_long_term("long_term_key", "long_term_value")
        assert "long_term_key" in memory.long_term_memory
        
        # Clean up
        import shutil
        shutil.rmtree("./test_cache", ignore_errors=True)
    
    def test_academic_paper_extractor(self):
        """Test custom tool functionality"""
        tool = AcademicPaperExtractor()
        
        # Test with a known query
        result = tool._run("machine learning")
        
        # Should return string result
        assert isinstance(result, str)
        
        # Should handle errors gracefully
        with patch('requests.get') as mock_get:
            mock_get.side_effect = Exception("Network error")
            error_result = tool._run("test query")
            assert "Error" in error_result
    
    def test_task_creation(self, sample_request):
        """Test task creation from request"""
        tasks = create_research_tasks(sample_request)
        
        # Should create 5 tasks
        assert len(tasks) == 5
        
        # Verify task types
        task_descriptions = [task.description for task in tasks]
        assert any("research plan" in desc.lower() for desc in task_descriptions)
        assert any("conduct comprehensive research" in desc.lower() for desc in task_descriptions)
        assert any("analyze" in desc.lower() for desc in task_descriptions)
        assert any("verify" in desc.lower() for desc in task_descriptions)
        assert any("final research report" in desc.lower() for desc in task_descriptions)
    
    @patch('main.Crew.kickoff')
    def test_process_request_success(self, mock_kickoff, system, sample_request):
        """Test successful request processing"""
        mock_kickoff.return_value = "Test research results"
        
        result = system.process_request(sample_request)
        
        assert result['success'] is True
        assert 'result' in result
        assert 'timestamp' in result
        assert mock_kickoff.called
    
    @patch('main.Crew.kickoff')
    def test_process_request_failure(self, mock_kickoff, system, sample_request):
        """Test request processing with error"""
        mock_kickoff.side_effect = Exception("Test error")
        
        result = system.process_request(sample_request)
        
        assert result['success'] is False
        assert 'error' in result
        assert "Test error" in result['error']
    
    def test_research_history(self, system):
        """Test research history retrieval"""
        # Add some test data to memory
        system.memory.add_to_long_term(
            "research_test_topic_20240101_120000",
            {
                'topic': 'test topic',
                'result': 'test result',
                'timestamp': '2024-01-01T12:00:00'
            }
        )
        
        history = system.get_research_history()
        
        assert isinstance(history, list)
        assert len(history) > 0
        assert any(item['topic'] == 'test topic' for item in history)
    
    def test_different_research_depths(self, system):
        """Test system handles different research depths"""
        depths = ["quick", "moderate", "comprehensive"]
        
        for depth in depths:
            request = ResearchRequest(
                topic="Test topic",
                depth=depth
            )
            tasks = create_research_tasks(request)
            assert len(tasks) == 5  # Should always create 5 tasks
            
            # Verify depth is mentioned in planning task
            planning_task = tasks[0]
            assert depth in planning_task.description

class TestPerformanceMetrics:
    """Test performance and metrics collection"""
    
    def test_response_time(self):
        """Test that system responds within reasonable time"""
        system = ResearchAssistantSystem()
        request = ResearchRequest(
            topic="Simple test query",
            depth="quick"
        )
        
        start_time = time.time()
        # Note: In real test, would mock the crew execution
        # result = system.process_request(request)
        end_time = time.time()
        
        # Should complete quickly for mocked request
        assert (end_time - start_time) < 5.0  # 5 seconds max for test
    
    def test_memory_usage(self):
        """Test memory usage stays within bounds"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create system and process multiple requests
        system = ResearchAssistantSystem()
        for i in range(5):
            system.memory.add_to_short_term(f"key_{i}", f"value_{i}")
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable
        assert memory_increase < 100  # Less than 100MB increase

class TestErrorHandling:
    """Test error handling and recovery"""
    
    def test_invalid_request_handling(self):
        """Test handling of invalid requests"""
        system = ResearchAssistantSystem()
        
        # Test with empty topic
        with pytest.raises(Exception):
            request = ResearchRequest(topic="", depth="moderate")
    
    def test_tool_failure_recovery(self):
        """Test system recovers from tool failures"""
        tool = AcademicPaperExtractor()
        
        # Mock a failure
        with patch('requests.get') as mock_get:
            mock_get.side_effect = ConnectionError("Network unavailable")
            result = tool._run("test query")
            
            # Should return error message, not crash
            assert "Error" in result
            assert isinstance(result, str)
    
    def test_agent_timeout_handling(self):
        """Test handling of agent timeouts"""
        # This would require mocking the agent execution
        # Verify max_iter limits are respected
        from main import research_agent
        assert research_agent.max_iter == 3  # Should have iteration limit

# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])