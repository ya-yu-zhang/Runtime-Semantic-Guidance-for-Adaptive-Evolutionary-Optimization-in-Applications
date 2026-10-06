"""
Custom Exception Classes

Provides detailed error information and exception handling
for the SLIM-SACCCA framework.
"""

from typing import Any, Optional, Dict


class CCCAException(Exception):
    """
    Base exception class for CCCA framework
    
    Base class for all custom exceptions in the framework.
    """
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        """
        Args:
            message: Error message
            details: Additional error details dictionary
        """
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        """Format error message with details"""
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} (Details: {details_str})"
        return self.message


# ==================== Configuration Exceptions ====================

class ConfigurationError(CCCAException):
    """
    Configuration error exception
    
    Raised when configuration parameters are invalid, missing, or inconsistent.
    """
    
    def __init__(self, parameter: str, value: Any = None, reason: str = ""):
        """
        Args:
            parameter: Configuration parameter name
            value: Invalid value
            reason: Error reason
        """
        message = f"Invalid configuration for parameter '{parameter}'"
        if reason:
            message += f": {reason}"
        
        details = {"parameter": parameter}
        if value is not None:
            details["value"] = value
        
        super().__init__(message, details)


class MissingConfigError(ConfigurationError):
    """Missing required configuration parameter"""
    
    def __init__(self, parameter: str):
        super().__init__(
            parameter=parameter,
            reason="This parameter is required but not provided"
        )


# ==================== Optimization Exceptions ====================

class OptimizationError(CCCAException):
    """
    Optimization process error
    
    General error occurring during optimization execution.
    """
    pass


class ConvergenceError(OptimizationError):
    """
    Convergence failure error
    
    Raised when algorithm fails to converge or converges to unreasonable values.
    """
    
    def __init__(self, iteration: int, fitness: float, reason: str = ""):
        message = f"Convergence failed at iteration {iteration}"
        if reason:
            message += f": {reason}"
        
        super().__init__(
            message,
            details={"iteration": iteration, "fitness": fitness}
        )


class PopulationError(OptimizationError):
    """
    Population-related error
    
    Raised when population initialization, update, or validation fails.
    """
    
    def __init__(self, reason: str, population_size: Optional[int] = None):
        message = f"Population error: {reason}"
        details = {}
        if population_size is not None:
            details["population_size"] = population_size
        
        super().__init__(message, details)


class ObjectiveFunctionError(OptimizationError):
    """
    Objective function evaluation error
    
    Raised when objective function execution fails or returns invalid values.
    """
    
    def __init__(self, reason: str, position: Optional[Any] = None):
        message = f"Objective function evaluation failed: {reason}"
        details = {}
        if position is not None:
            details["position"] = str(position)
        
        super().__init__(message, details)


# ==================== Constraint Exceptions ====================

class ConstraintError(CCCAException):
    """Base exception for constraint-related errors"""
    pass


class ConstraintViolationError(ConstraintError):
    """
    Constraint violation error
    
    Raised when parameters violate constraint conditions.
    """
    
    def __init__(
        self,
        parameter: str,
        value: float,
        constraint_type: str,
        constraint_value: Any
    ):
        """
        Args:
            parameter: Parameter name
            value: Value violating the constraint
            constraint_type: Constraint type (min, max, range, etc.)
            constraint_value: Constraint value
        """
        message = (
            f"Parameter '{parameter}' value {value} violates "
            f"{constraint_type} constraint: {constraint_value}"
        )
        
        super().__init__(
            message,
            details={
                "parameter": parameter,
                "value": value,
                "constraint_type": constraint_type,
                "constraint_value": constraint_value
            }
        )


class InfeasibleSolutionError(ConstraintError):
    """
    Infeasible solution error
    
    Raised when no solution satisfying all constraints can be found.
    """
    
    def __init__(self, violated_constraints: list):
        message = f"No feasible solution found. Violated constraints: {violated_constraints}"
        super().__init__(message, details={"violated_constraints": violated_constraints})


# ==================== LLM Exceptions ====================

class LLMError(CCCAException):
    """Base exception for LLM-related errors"""
    pass


class LLMAPIError(LLMError):
    """
    LLM API call error
    
    Raised when API call fails, times out, or returns an error.
    """
    
    def __init__(self, reason: str, api_name: str = "OpenAI", status_code: Optional[int] = None):
        message = f"{api_name} API error: {reason}"
        details = {"api_name": api_name}
        if status_code is not None:
            details["status_code"] = status_code
        
        super().__init__(message, details)


class LLMResponseError(LLMError):
    """
    LLM response parsing error
    
    Raised when LLM response cannot be parsed or has incorrect format.
    """
    
    def __init__(self, response: str, expected_format: str = ""):
        message = "Failed to parse LLM response"
        if expected_format:
            message += f" (expected format: {expected_format})"
        
        super().__init__(
            message,
            details={"response": response[:200], "expected_format": expected_format}
        )


class LLMTimeoutError(LLMError):
    """LLM API call timeout error"""
    
    def __init__(self, timeout: float):
        super().__init__(
            f"LLM API call timeout after {timeout} seconds",
            details={"timeout": timeout}
        )


# ==================== Reinforcement Learning Exceptions ====================

class RLError(CCCAException):
    """Base exception for reinforcement learning errors"""
    pass


class RLTrainingError(RLError):
    """
    RL training error
    
    Error occurring during reinforcement learning training process.
    """
    
    def __init__(self, model_type: str, reason: str, epoch: Optional[int] = None):
        message = f"{model_type} training error: {reason}"
        details = {"model_type": model_type}
        if epoch is not None:
            details["epoch"] = epoch
        
        super().__init__(message, details)


class RLStateError(RLError):
    """
    RL state error
    
    Raised when state feature extraction or validation fails.
    """
    
    def __init__(self, reason: str, state_dim: Optional[int] = None):
        message = f"RL state error: {reason}"
        details = {}
        if state_dim is not None:
            details["state_dim"] = state_dim
        
        super().__init__(message, details)


class RLActionError(RLError):
    """
    RL action error
    
    Raised when action selection or application fails.
    """
    
    def __init__(self, reason: str, action: Optional[Any] = None):
        message = f"RL action error: {reason}"
        details = {}
        if action is not None:
            details["action"] = str(action)
        
        super().__init__(message, details)


# ==================== Application Exceptions ====================

class ApplicationError(CCCAException):
    """Base exception for application-specific errors (UAV, WSN, etc.)"""
    pass


class SimulationError(ApplicationError):
    """
    Simulation error
    
    Raised when simulation model execution fails.
    """
    
    def __init__(self, model_name: str, reason: str, parameters: Optional[Dict] = None):
        message = f"Simulation model '{model_name}' error: {reason}"
        details = {"model_name": model_name}
        if parameters:
            details["parameters"] = parameters
        
        super().__init__(message, details)


class SafetyViolationError(ApplicationError):
    """
    Safety violation error
    
    Raised when operating parameters violate safety limits
    (e.g., UAV collision, WSN coverage failure).
    """
    
    def __init__(self, parameter: str, value: float, safe_range: tuple):
        message = (
            f"SAFETY VIOLATION: Parameter '{parameter}' value {value} "
            f"outside safe range {safe_range}"
        )
        
        super().__init__(
            message,
            details={
                "parameter": parameter,
                "value": value,
                "safe_range": safe_range,
                "severity": "CRITICAL"
            }
        )


class EnvironmentError(ApplicationError):
    """
    Environment error
    
    Raised when environment setup or interaction fails.
    """
    
    def __init__(self, source: str, reason: str):
        message = f"Environment '{source}' error: {reason}"
        super().__init__(message, details={"source": source})


# ==================== Data Exceptions ====================

class DataError(CCCAException):
    """Base exception for data-related errors"""
    pass


class InvalidDataError(DataError):
    """
    Invalid data error
    
    Raised when input data format, type, or value does not meet requirements.
    """
    
    def __init__(self, data_type: str, reason: str):
        message = f"Invalid {data_type} data: {reason}"
        super().__init__(message, details={"data_type": data_type})


class DataDimensionError(DataError):
    """
    Data dimension error
    
    Raised when data dimensions do not match.
    """
    
    def __init__(self, expected: int, actual: int, context: str = ""):
        message = f"Dimension mismatch: expected {expected}, got {actual}"
        if context:
            message += f" ({context})"
        
        super().__init__(
            message,
            details={"expected": expected, "actual": actual, "context": context}
        )


# ==================== Testing and Debugging Exceptions ====================

class TestError(CCCAException):
    """Test-related error (for testing purposes only)"""
    pass


if __name__ == "__main__":
    """Test exception classes"""
    
    print("="*60)
    print("Testing Custom Exception Classes")
    print("="*60)
    
    # Test 1: Configuration error
    print("\nTest 1: ConfigurationError")
    try:
        raise ConfigurationError("N_pop", -10, "Population size must be positive")
    except ConfigurationError as e:
        print(f"Caught exception: {e}")
        print(f"Details: {e.details}")
    
    # Test 2: Constraint violation error
    print("\nTest 2: ConstraintViolationError")
    try:
        raise ConstraintViolationError("temperature", 200, "max", 150)
    except ConstraintViolationError as e:
        print(f"Caught exception: {e}")
        print(f"Details: {e.details}")
    
    # Test 3: LLM API error
    print("\nTest 3: LLMAPIError")
    try:
        raise LLMAPIError("Rate limit exceeded", status_code=429)
    except LLMAPIError as e:
        print(f"Caught exception: {e}")
        print(f"Details: {e.details}")
    
    # Test 4: Safety violation error
    print("\nTest 4: SafetyViolationError")
    try:
        raise SafetyViolationError("pressure", 2.5, (0.2, 2.0))
    except SafetyViolationError as e:
        print(f"Caught exception: {e}")
        print(f"Details: {e.details}")
    
    # Test 5: RL training error
    print("\nTest 5: RLTrainingError")
    try:
        raise RLTrainingError("PPO", "Gradient explosion detected", epoch=42)
    except RLTrainingError as e:
        print(f"Caught exception: {e}")
        print(f"Details: {e.details}")
    
    print("\n" + "="*60)
    print("All exception tests completed!")
    print("="*60)
