"""
Unified Logging Management System
Provides structured, configurable logging functionality
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Union, Dict
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Colored console log formatter"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Purple
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record and add color"""
        # Save original levelname
        levelname = record.levelname
        
        # Add color
        if levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[levelname]}{self.BOLD}"
                f"{levelname:8s}{self.RESET}"
            )
        
        # Format message
        result = super().format(record)
        
        # Restore original levelname
        record.levelname = levelname
        
        return result


class StructuredFormatter(logging.Formatter):
    """Structured log formatter (for files)"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format as structured log"""
        # Add extra fields
        record.module_path = f"{record.module}.{record.funcName}"
        
        return super().format(record)


def setup_logger(
    name: str = "llm_rl_ccca",
    level: Union[int, str] = logging.INFO,
    log_dir: Optional[Path] = None,
    log_file: Optional[str] = None,
    console: bool = True,
    file_logging: bool = True,
    rotating: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> logging.Logger:
    """Set up unified logger
    
    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Log file directory
        log_file: Log file name (if None, auto-generate with timestamp)
        console: Whether to output to console
        file_logging: Whether to output to file
        rotating: Whether to use rotating file (by size)
        max_bytes: Maximum log file size (bytes)
        backup_count: Number of backup files to keep
        
    Returns:
        Configured Logger object
        
    Example:
        >>> logger = setup_logger("my_module", level=logging.DEBUG)
        >>> logger.info("This is an info message")
        >>> logger.error("This is an error", exc_info=True)
    """
    # Convert string level to integer
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    
    # Get or create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []  # Clear existing handlers
    logger.propagate = False  # Don't propagate to parent logger
    
    # Console Handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # Console format: concise with color
        console_format = (
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_formatter = ColoredFormatter(
            console_format,
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    
    # File Handler
    if file_logging:
        # Determine log directory
        if log_dir is None:
            log_dir = Path("logs")
        else:
            log_dir = Path(log_dir)
        
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine log file name
        if log_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = f"{name}_{timestamp}.log"
        
        log_path = log_dir / log_file
        
        # Select Handler type
        if rotating:
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding='utf-8'
            )
        else:
            file_handler = logging.FileHandler(
                log_path,
                encoding='utf-8'
            )
        
        file_handler.setLevel(logging.DEBUG)  # File logs all levels
        
        # File format: detailed structured
        file_format = (
            '%(asctime)s - %(name)s - [%(levelname)s] - '
            '%(module_path)s:%(lineno)d - %(message)s'
        )
        file_formatter = StructuredFormatter(
            file_format,
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = "llm_rl_ccca") -> logging.Logger:
    """Get configured logger
    
    Args:
        name: Logger name
        
    Returns:
        Logger object
    """
    logger = logging.getLogger(name)
    
    # If logger has no handlers, use default configuration
    if not logger.handlers:
        return setup_logger(name)
    
    return logger


class LoggerContext:
    """Logger context manager for temporarily changing log level"""
    
    def __init__(self, logger: logging.Logger, level: int):
        """
        Args:
            logger: Logger object
            level: Temporary log level
        """
        self.logger = logger
        self.level = level
        self.old_level = None
    
    def __enter__(self):
        """Enter context"""
        self.old_level = self.logger.level
        self.logger.setLevel(self.level)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context"""
        self.logger.setLevel(self.old_level)


# Create default logger instance
default_logger = setup_logger()


# Convenience functions
def debug(msg: str, *args, **kwargs):
    """Log DEBUG level message"""
    default_logger.debug(msg, *args, **kwargs)


def info(msg: str, *args, **kwargs):
    """Log INFO level message"""
    default_logger.info(msg, *args, **kwargs)


def warning(msg: str, *args, **kwargs):
    """Log WARNING level message"""
    default_logger.warning(msg, *args, **kwargs)


def error(msg: str, *args, **kwargs):
    """Log ERROR level message"""
    default_logger.error(msg, *args, **kwargs)


def critical(msg: str, *args, **kwargs):
    """Log CRITICAL level message"""
    default_logger.critical(msg, *args, **kwargs)


class PerformanceLogger:
    """
    Performance monitoring logger with timing utilities.
    
    Tracks execution time of code sections and logs performance metrics.
    
    Example:
        >>> logger = setup_logger("my_module")
        >>> perf = PerformanceLogger(logger)
        >>> 
        >>> # Method 1: Manual timing
        >>> perf.start_timer("optimization")
        >>> # ... expensive operation ...
        >>> perf.end_timer("optimization")
        >>> 
        >>> # Method 2: Context manager
        >>> with perf.timer("data_loading"):
        ...     # ... load data ...
        ...     pass
    """
    
    def __init__(self, logger: logging.Logger):
        """
        Initialize performance logger.
        
        Args:
            logger: Logger object to use for output
        """
        self.logger = logger
        self.start_times = {}
        self.durations = {}
    
    def start_timer(self, name: str) -> None:
        """
        Start timing a section.
        
        Args:
            name: Name of the section to time
        """
        import time
        self.start_times[name] = time.time()
        self.logger.debug(f"Started timing: {name}")
    
    def end_timer(self, name: str) -> float:
        """
        End timing and log duration.
        
        Args:
            name: Name of the section
        
        Returns:
            Duration in seconds
        """
        import time
        if name not in self.start_times:
            self.logger.warning(f"No start time for: {name}")
            return 0.0
        
        duration = time.time() - self.start_times[name]
        self.durations[name] = duration
        del self.start_times[name]
        
        self.logger.info(f"Completed: {name} ({duration:.3f}s)")
        return duration
    
    def timer(self, name: str):
        """
        Context manager for timing.
        
        Args:
            name: Name of the section to time
        
        Returns:
            TimerContext object
        
        Example:
            >>> with perf.timer("optimization"):
            ...     # ... expensive operation ...
            ...     pass
        """
        return TimerContext(self, name)
    
    def get_summary(self) -> Dict[str, float]:
        """
        Get summary of all recorded durations.
        
        Returns:
            Dictionary mapping section names to durations
        """
        return self.durations.copy()
    
    def print_summary(self) -> None:
        """Print summary of all recorded durations."""
        if not self.durations:
            self.logger.info("No timing data recorded")
            return
        
        self.logger.info("=" * 70)
        self.logger.info("Performance Summary")
        self.logger.info("=" * 70)
        
        # Sort by duration (descending)
        sorted_items = sorted(self.durations.items(), key=lambda x: x[1], reverse=True)
        
        total_time = sum(self.durations.values())
        
        for name, duration in sorted_items:
            percentage = (duration / total_time * 100) if total_time > 0 else 0
            self.logger.info(f"  {name:<30} {duration:>10.3f}s  ({percentage:>5.1f}%)")
        
        self.logger.info("-" * 70)
        self.logger.info(f"  {'Total':<30} {total_time:>10.3f}s  (100.0%)")
        self.logger.info("=" * 70)


class TimerContext:
    """
    Timer context manager.
    
    Automatically starts and ends timing when entering/exiting context.
    """
    
    def __init__(self, perf_logger: PerformanceLogger, name: str):
        """
        Initialize timer context.
        
        Args:
            perf_logger: PerformanceLogger object
            name: Name of the section to time
        """
        self.perf_logger = perf_logger
        self.name = name
        self.duration = None
    
    def __enter__(self):
        """Enter context and start timing."""
        self.perf_logger.start_timer(self.name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and end timing."""
        self.duration = self.perf_logger.end_timer(self.name)
        return False  # Don't suppress exceptions


if __name__ == "__main__":
    """Test logging system"""
    
    # Test 1: Basic logging
    print("\n" + "="*60)
    print("Test 1: Basic Logging Functionality")
    print("="*60)
    
    logger = setup_logger("test_logger", level=logging.DEBUG)
    
    logger.debug("This is a DEBUG message")
    logger.info("This is an INFO message")
    logger.warning("This is a WARNING message")
    logger.error("This is an ERROR message")
    logger.critical("This is a CRITICAL message")
    
    # Test 2: Logging with exception info
    print("\n" + "="*60)
    print("Test 2: Exception Logging")
    print("="*60)
    
    try:
        1 / 0
    except ZeroDivisionError:
        logger.error("Caught division by zero error", exc_info=True)
    
    # Test 3: Logger context
    print("\n" + "="*60)
    print("Test 3: Logger Context Manager")
    print("="*60)
    
    logger.info("Normal INFO level")
    
    with LoggerContext(logger, logging.WARNING):
        logger.info("This INFO won't be displayed")
        logger.warning("This WARNING will be displayed")
    
    logger.info("Restored to normal INFO level")
    
    # Test 4: Convenience functions
    print("\n" + "="*60)
    print("Test 4: Convenience Functions")
    print("="*60)
    
    info("Logging INFO using convenience function")
    warning("Logging WARNING using convenience function")
    error("Logging ERROR using convenience function")
    
    # Test 5: Performance Logger
    print("\n" + "="*60)
    print("Test 5: Performance Logger")
    print("="*60)
    
    perf = PerformanceLogger(logger)
    
    # Manual timing
    import time
    perf.start_timer("task1")
    time.sleep(0.1)
    perf.end_timer("task1")
    
    # Context manager timing
    with perf.timer("task2"):
        time.sleep(0.05)
    
    with perf.timer("task3"):
        time.sleep(0.15)
    
    # Print summary
    perf.print_summary()
    
    print("\nLogging system test complete!")
    print("Log file location: logs/")
