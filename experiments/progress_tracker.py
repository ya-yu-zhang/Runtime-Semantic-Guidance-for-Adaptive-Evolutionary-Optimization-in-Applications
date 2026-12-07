"""
Progress Tracking Utilities for Experiments

Provides progress bars and status tracking for long-running experiments.
"""

import sys
from typing import Optional, Callable
from datetime import datetime, timedelta
import time


class ProgressTracker:
    """
    Simple progress tracker for experiments without external dependencies
    
    Provides a clean progress bar that works in all environments.
    """
    
    def __init__(
        self,
        total: int,
        description: str = "",
        unit: str = "it",
        bar_length: int = 50,
        show_eta: bool = True
    ):
        """
        Initialize progress tracker
        
        Args:
            total: Total number of iterations
            description: Description of the task
            unit: Unit name for iterations
            bar_length: Length of progress bar in characters
            show_eta: Show estimated time to completion
        """
        self.total = total
        self.description = description
        self.unit = unit
        self.bar_length = bar_length
        self.show_eta = show_eta
        
        self.current = 0
        self.start_time = time.time()
        self.last_print_time = self.start_time
        
    def update(self, n: int = 1):
        """
        Update progress by n steps
        
        Args:
            n: Number of steps to advance
        """
        self.current = min(self.current + n, self.total)
        self._print_progress()
    
    def _print_progress(self):
        """Print progress bar"""
        # Calculate progress
        if self.total > 0:
            percent = 100.0 * self.current / self.total
            filled = int(self.bar_length * self.current / self.total)
        else:
            percent = 100.0
            filled = self.bar_length
        
        # Build progress bar
        bar = '#' * filled + '-' * (self.bar_length - filled)
        
        # Calculate timing
        elapsed = time.time() - self.start_time
        
        # Build status line
        status_parts = []
        
        # Description
        if self.description:
            status_parts.append(self.description)
        
        # Progress bar
        status_parts.append(f"|{bar}|")
        
        # Percentage
        status_parts.append(f"{percent:6.2f}%")
        
        # Counter
        status_parts.append(f"{self.current}/{self.total} {self.unit}")
        
        # Timing info
        if self.current > 0:
            # Elapsed time
            elapsed_str = self._format_time(elapsed)
            status_parts.append(f"[{elapsed_str}")
            
            # ETA
            if self.show_eta and self.current < self.total:
                rate = self.current / elapsed
                remaining = (self.total - self.current) / rate
                eta_str = self._format_time(remaining)
                status_parts.append(f"<{eta_str}")
            
            # Speed
            speed = self.current / elapsed
            status_parts.append(f"{speed:.2f}{self.unit}/s]")
        
        # Print with carriage return
        status_line = " ".join(status_parts)
        sys.stdout.write(f"\r{status_line}")
        sys.stdout.flush()
        
        # New line at completion
        if self.current >= self.total:
            sys.stdout.write("\n")
            sys.stdout.flush()
    
    def _format_time(self, seconds: float) -> str:
        """Format time in human-readable format"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}:{secs:02d}"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}:{minutes:02d}:00"
    
    def close(self):
        """Close progress tracker"""
        if self.current < self.total:
            self.current = self.total
            self._print_progress()
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, *args):
        """Context manager exit"""
        self.close()


class ExperimentTracker:
    """
    High-level experiment progress tracker
    
    Tracks multiple experiments with nested progress bars.
    """
    
    def __init__(
        self,
        total_experiments: int,
        runs_per_experiment: int,
        experiment_name: str = "Experiments"
    ):
        """
        Initialize experiment tracker
        
        Args:
            total_experiments: Total number of experiments
            runs_per_experiment: Number of runs per experiment
            experiment_name: Name of the experiment set
        """
        self.total_experiments = total_experiments
        self.runs_per_experiment = runs_per_experiment
        self.experiment_name = experiment_name
        
        self.current_experiment = 0
        self.current_run = 0
        
        self.start_time = time.time()
        
        # Statistics
        self.completed_experiments = 0
        self.failed_experiments = 0
        
    def start_experiment(self, experiment_id: str):
        """Start a new experiment"""
        self.current_experiment += 1
        self.current_run = 0
        
        elapsed = time.time() - self.start_time
        
        print(f"\n{'='*70}")
        print(f"Experiment {self.current_experiment}/{self.total_experiments}: {experiment_id}")
        print(f"Elapsed: {self._format_time(elapsed)}")
        print(f"{'='*70}")
    
    def create_run_progress(self) -> ProgressTracker:
        """Create progress tracker for runs"""
        return ProgressTracker(
            total=self.runs_per_experiment,
            description=f"  Runs",
            unit="run"
        )
    
    def complete_experiment(self, success: bool = True):
        """Mark experiment as complete"""
        if success:
            self.completed_experiments += 1
            status = "Completed"
        else:
            self.failed_experiments += 1
            status = "Failed"
        
        print(f"{status} - {self.completed_experiments}/{self.total_experiments} experiments done")
    
    def print_summary(self):
        """Print final summary"""
        elapsed = time.time() - self.start_time
        
        print(f"\n{'='*70}")
        print(f"EXPERIMENT SUMMARY: {self.experiment_name}")
        print(f"{'='*70}")
        print(f"Total Time:          {self._format_time(elapsed)}")
        print(f"Completed:           {self.completed_experiments}/{self.total_experiments}")
        print(f"Failed:              {self.failed_experiments}/{self.total_experiments}")
        print(f"Success Rate:        {100*self.completed_experiments/self.total_experiments:.1f}%")
        print(f"{'='*70}\n")
    
    def _format_time(self, seconds: float) -> str:
        """Format time in human-readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"


# Try to import tqdm for enhanced progress bars
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
    
    def create_progress_bar(total, description="", unit="it", **kwargs):
        """Create tqdm progress bar if available"""
        return tqdm(
            total=total,
            desc=description,
            unit=unit,
            ncols=100,
            **kwargs
        )
    
except ImportError:
    TQDM_AVAILABLE = False
    
    def create_progress_bar(total, description="", unit="it", **kwargs):
        """Fallback to simple progress tracker"""
        return ProgressTracker(
            total=total,
            description=description,
            unit=unit
        )


# Convenience function
def track_progress(iterable, description="", total=None, unit="it"):
    """
    Track progress over an iterable
    
    Args:
        iterable: Iterable to track
        description: Description of the task
        total: Total iterations (auto-detected if possible)
        unit: Unit name
    
    Yields:
        Items from iterable
    
    Example:
        >>> for item in track_progress(range(100), "Processing"):
        ...     process(item)
    """
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = 0
    
    if TQDM_AVAILABLE:
        for item in tqdm(iterable, desc=description, unit=unit, ncols=100):
            yield item
    else:
        tracker = ProgressTracker(total=total, description=description, unit=unit)
        for item in iterable:
            yield item
            tracker.update(1)
        tracker.close()


# Example usage
if __name__ == "__main__":
    print("Testing Progress Tracking Utilities")
    print("="*70)
    
    # Test 1: Simple progress tracker
    print("\n1. Testing Simple Progress Tracker")
    with ProgressTracker(total=100, description="Processing", unit="item") as tracker:
        for i in range(100):
            time.sleep(0.01)  # Simulate work
            tracker.update(1)
    
    # Test 2: Experiment tracker
    print("\n2. Testing Experiment Tracker")
    exp_tracker = ExperimentTracker(
        total_experiments=3,
        runs_per_experiment=10,
        experiment_name="Test Experiments"
    )
    
    for exp_id in ["Sphere", "Rastrigin", "Ackley"]:
        exp_tracker.start_experiment(exp_id)
        
        with exp_tracker.create_run_progress() as run_tracker:
            for run in range(10):
                time.sleep(0.05)  # Simulate run
                run_tracker.update(1)
        
        exp_tracker.complete_experiment(success=True)
    
    exp_tracker.print_summary()
    
    # Test 3: track_progress helper
    print("\n3. Testing track_progress Helper")
    for i in track_progress(range(50), "Items", unit="item"):
        time.sleep(0.02)
    
    print("\nAll tests completed!")
