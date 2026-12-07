"""
Performance Optimization Utilities

Provides caching, indexing, and performance monitoring utilities
for the SLIM-SACCCA framework.
"""

import time
import numpy as np
from typing import Callable, Dict, Any, Optional
from functools import wraps, lru_cache
from collections import OrderedDict


class LRUCache:
    """
    Least Recently Used (LRU) Cache implementation
    
    More memory-efficient than unlimited caching for long-running optimizations.
    """
    
    def __init__(self, maxsize: int = 1000):
        """
        Args:
            maxsize: Maximum number of cached items
        """
        self.cache = OrderedDict()
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
    
    def get(self, key):
        """Get item from cache"""
        if key in self.cache:
            self.hits += 1
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            return self.cache[key]
        else:
            self.misses += 1
            return None
    
    def put(self, key, value):
        """Put item in cache"""
        if key in self.cache:
            # Update existing item
            self.cache.move_to_end(key)
        else:
            # Add new item
            if len(self.cache) >= self.maxsize:
                # Remove oldest item
                self.cache.popitem(last=False)
        
        self.cache[key] = value
    
    def clear(self):
        """Clear all cached items"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        
        return {
            'size': len(self.cache),
            'maxsize': self.maxsize,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'total_accesses': total
        }


class PerformanceMonitor:
    """
    Performance monitoring and profiling utility
    
    Tracks execution time and call counts for optimization components.
    """
    
    def __init__(self):
        """Initialize performance monitor"""
        self.timings = {}
        self.call_counts = {}
    
    def time_function(self, func: Callable) -> Callable:
        """
        Decorator to time function execution
        
        Args:
            func: Function to time
            
        Returns:
            Wrapped function with timing
        """
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time
            
            func_name = func.__name__
            if func_name not in self.timings:
                self.timings[func_name] = []
                self.call_counts[func_name] = 0
            
            self.timings[func_name].append(elapsed)
            self.call_counts[func_name] += 1
            
            return result
        
        return wrapper
    
    def get_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Get timing statistics for all monitored functions
        
        Returns:
            Dictionary with statistics for each function
        """
        stats = {}
        
        for func_name, times in self.timings.items():
            if times:
                stats[func_name] = {
                    'calls': self.call_counts[func_name],
                    'total_time': sum(times),
                    'avg_time': np.mean(times),
                    'min_time': np.min(times),
                    'max_time': np.max(times),
                    'std_time': np.std(times)
                }
        
        return stats
    
    def print_report(self):
        """Print formatted performance report"""
        stats = self.get_statistics()
        
        if not stats:
            print("No performance data collected.")
            return
        
        print("\n" + "="*80)
        print("  Performance Report")
        print("="*80)
        print(f"{'Function':<30} {'Calls':>8} {'Total(s)':>12} {'Avg(ms)':>12} {'Min(ms)':>12} {'Max(ms)':>12}")
        print("-"*80)
        
        # Sort by total time (descending)
        sorted_stats = sorted(
            stats.items(),
            key=lambda x: x[1]['total_time'],
            reverse=True
        )
        
        for func_name, func_stats in sorted_stats:
            print(
                f"{func_name:<30} "
                f"{func_stats['calls']:>8} "
                f"{func_stats['total_time']:>12.4f} "
                f"{func_stats['avg_time']*1000:>12.4f} "
                f"{func_stats['min_time']*1000:>12.4f} "
                f"{func_stats['max_time']*1000:>12.4f}"
            )
        
        print("="*80 + "\n")
    
    def reset(self):
        """Reset all timing data"""
        self.timings.clear()
        self.call_counts.clear()


class SpatialIndex:
    """
    Simple spatial index for fast similarity search
    
    Uses a grid-based approach for approximate nearest neighbor search.
    Useful for knowledge graph node retrieval.
    """
    
    def __init__(self, dim: int, bounds: tuple, grid_size: int = 10):
        """
        Args:
            dim: Problem dimensionality
            bounds: Search space bounds (lower, upper)
            grid_size: Number of grid cells per dimension
        """
        self.dim = dim
        self.bounds = bounds
        self.grid_size = grid_size
        
        # Grid-based index
        self.grid = {}
        
        # All points (for exact search if needed)
        self.points = []
        self.data = []
    
    def _get_grid_cell(self, point: np.ndarray) -> tuple:
        """Get grid cell indices for a point"""
        normalized = (point - self.bounds[0]) / (self.bounds[1] - self.bounds[0])
        indices = np.floor(normalized * self.grid_size).astype(int)
        indices = np.clip(indices, 0, self.grid_size - 1)
        return tuple(indices)
    
    def add(self, point: np.ndarray, data: Any):
        """Add point with associated data to index"""
        cell = self._get_grid_cell(point)
        
        if cell not in self.grid:
            self.grid[cell] = []
        
        self.grid[cell].append(len(self.points))
        self.points.append(point)
        self.data.append(data)
    
    def query_nearby(self, point: np.ndarray, k: int = 5) -> list:
        """
        Query k nearest neighbors (approximate)
        
        Args:
            point: Query point
            k: Number of neighbors to return
            
        Returns:
            List of (index, distance, data) tuples
        """
        cell = self._get_grid_cell(point)
        
        # Search in current cell and neighboring cells
        candidates = []
        
        # Generate neighboring cells
        offsets = [-1, 0, 1]
        for offset in np.ndindex(*([3] * self.dim)):
            neighbor_cell = tuple(
                np.clip(
                    np.array(cell) + np.array(offset) - 1,
                    0,
                    self.grid_size - 1
                )
            )
            
            if neighbor_cell in self.grid:
                candidates.extend(self.grid[neighbor_cell])
        
        # Compute distances and sort
        if not candidates:
            return []
        
        distances = []
        for idx in candidates:
            dist = np.linalg.norm(self.points[idx] - point)
            distances.append((idx, dist, self.data[idx]))
        
        distances.sort(key=lambda x: x[1])
        
        return distances[:k]
    
    def clear(self):
        """Clear the index"""
        self.grid.clear()
        self.points.clear()
        self.data.clear()


# Global performance monitor instance
_global_monitor = None


def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor instance"""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = PerformanceMonitor()
    return _global_monitor


def timed(func: Callable) -> Callable:
    """
    Decorator to automatically time function execution
    
    Usage:
        @timed
        def my_function():
            # ... code ...
    """
    monitor = get_performance_monitor()
    return monitor.time_function(func)


# Example usage
if __name__ == "__main__":
    print("Testing Performance Utilities")
    print("="*60)
    
    # Test LRU Cache
    print("\n1. Testing LRU Cache")
    cache = LRUCache(maxsize=3)
    
    cache.put('a', 1)
    cache.put('b', 2)
    cache.put('c', 3)
    
    print(f"Get 'a': {cache.get('a')}")  # Hit
    print(f"Get 'd': {cache.get('d')}")  # Miss
    
    cache.put('d', 4)  # Should evict 'b'
    print(f"Get 'b': {cache.get('b')}")  # Miss (evicted)
    
    print(f"Cache stats: {cache.get_stats()}")
    
    # Test Performance Monitor
    print("\n2. Testing Performance Monitor")
    monitor = PerformanceMonitor()
    
    @monitor.time_function
    def slow_function():
        time.sleep(0.1)
        return 42
    
    @monitor.time_function
    def fast_function():
        time.sleep(0.01)
        return 24
    
    for _ in range(5):
        slow_function()
    
    for _ in range(10):
        fast_function()
    
    monitor.print_report()
    
    # Test Spatial Index
    print("\n3. Testing Spatial Index")
    index = SpatialIndex(dim=2, bounds=(-10, 10), grid_size=5)
    
    # Add some random points
    np.random.seed(42)
    for i in range(20):
        point = np.random.uniform(-10, 10, 2)
        index.add(point, f"data_{i}")
    
    # Query nearest neighbors
    query_point = np.array([0.0, 0.0])
    neighbors = index.query_nearby(query_point, k=5)
    
    print(f"Query point: {query_point}")
    print("Nearest neighbors:")
    for idx, dist, data in neighbors:
        print(f"  {data}: distance={dist:.2f}")
    
    print("\n" + "="*60)
    print("All tests completed!")
