"""Tests for base metric plugin architecture."""

import pytest
from mas_eval.metrics.base import MetricPlugin
from mas_eval.metrics.registry import MetricRegistry, register_metric


class TestMetricPlugin:
    """Test cases for MetricPlugin base class."""
    
    def test_abstract_class_cannot_be_instantiated(self):
        """Test that MetricPlugin cannot be instantiated directly."""
        with pytest.raises(TypeError):
            MetricPlugin()
    
    def test_concrete_implementation(self):
        """Test that a concrete implementation works."""
        class TestMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 0.95
            
            def name(self):
                return "test_metric"
        
        metric = TestMetric()
        assert metric.name() == "test_metric"
        assert metric.compute({}, {}, {}) == 0.95
    
    def test_default_name_uses_class_name(self):
        """Test that default name uses class name."""
        class MyCustomMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return super().name()
        
        metric = MyCustomMetric()
        assert metric.name() == "MyCustomMetric"
    
    def test_custom_name_override(self):
        """Test that custom name can be provided."""
        class TestMetric(MetricPlugin):
            def __init__(self):
                super().__init__(name="custom_name")
            
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return super().name()
        
        metric = TestMetric()
        assert metric.name() == "custom_name"
    
    def test_setup_and_teardown_hooks(self):
        """Test that setup and teardown hooks can be overridden."""
        setup_called = []
        teardown_called = []
        
        class TestMetric(MetricPlugin):
            def setup(self, config=None):
                setup_called.append(config)
            
            def teardown(self):
                teardown_called.append(True)
            
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "test"
        
        metric = TestMetric()
        metric.setup({"key": "value"})
        metric.teardown()
        
        assert len(setup_called) == 1
        assert setup_called[0] == {"key": "value"}
        assert len(teardown_called) == 1


class TestMetricRegistry:
    """Test cases for MetricRegistry."""
    
    def setup_method(self):
        """Clear registry before each test."""
        registry = MetricRegistry()
        registry.clear()
    
    def test_singleton_pattern(self):
        """Test that registry is a singleton."""
        registry1 = MetricRegistry()
        registry2 = MetricRegistry()
        assert registry1 is registry2
    
    def test_register_metric(self):
        """Test registering a metric class."""
        class TestMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "test"
        
        registry = MetricRegistry()
        registry.register(TestMetric)
        
        assert "TestMetric" in registry.list_metrics()
    
    def test_get_metric_instance(self):
        """Test retrieving a metric instance."""
        class TestMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "test"
        
        registry = MetricRegistry()
        registry.register(TestMetric)
        
        metric = registry.get("TestMetric")
        assert metric is not None
        assert isinstance(metric, TestMetric)
    
    def test_register_metric_decorator(self):
        """Test the @register_metric decorator."""
        registry = MetricRegistry()
        
        @register_metric("decorated_metric")
        class DecoratedMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "decorated_metric"
        
        assert "decorated_metric" in registry.list_metrics()
        metric = registry.get("decorated_metric")
        assert metric is not None
    
    def test_duplicate_registration_raises_error(self):
        """Test that duplicate registration raises ValueError."""
        class TestMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "test"
        
        registry = MetricRegistry()
        registry.register(TestMetric)
        
        with pytest.raises(ValueError, match="already registered"):
            registry.register(TestMetric)
    
    def test_unregister_metric(self):
        """Test unregistering a metric."""
        class TestMetric(MetricPlugin):
            def compute(self, scenario, output, trace):
                return 1.0
            
            def name(self):
                return "test"
        
        registry = MetricRegistry()
        registry.register(TestMetric)
        
        assert registry.unregister("TestMetric") is True
        assert "TestMetric" not in registry.list_metrics()
        assert registry.unregister("TestMetric") is False

