import re
from typing import Optional

def extract_math_expression(query: str) -> Optional[str]:
    """
    Extract mathematical expressions from a query string.

    Args:
        query: Input query string

    Returns:
        Extracted math expression or None if not found
    """
    # Pattern to match basic math expressions
    # This is a simple pattern - can be enhanced for more complex expressions
    math_pattern = r'[\d\s\+\-\*\/\(\)\.\^]+'

    # Find all matches and join them
    matches = re.findall(math_pattern, query)
    if matches:
        expression = ''.join(matches).strip()
        # Clean up extra spaces
        expression = re.sub(r'\s+', '', expression)
        return expression if expression else None

    return None

def safe_evaluate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        Result as string or error message
    """
    try:
        # Define allowed builtins for safety
        allowed_names = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "pow": pow,
            "sum": sum,
            "len": len,
        }

        # Compile the expression to check for safety
        code = compile(expression, "<string>", "eval")

        # Check for dangerous operations (basic check)
        dangerous_patterns = ['import', 'exec', 'eval', '__', 'open', 'file']
        if any(pattern in expression.lower() for pattern in dangerous_patterns):
            return "Error: Potentially unsafe expression"

        # Evaluate with restricted globals
        result = eval(code, {"__builtins__": {}}, allowed_names)

        # Format the result
        if isinstance(result, float) and result.is_integer():
            result = int(result)

        return f"Result: {result}"

    except SyntaxError:
        return "Error: Invalid mathematical syntax"
    except NameError as e:
        return f"Error: Unknown function or variable - {str(e)}"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except OverflowError:
        return "Error: Result too large to compute"
    except Exception as e:
        return f"Error: {str(e)}"

def calculator(query: str) -> str:
    """
    Calculator tool that extracts and evaluates mathematical expressions.

    Args:
        query: Input query containing math expression

    Returns:
        Calculation result or error message
    """
    # Extract math expression from query
    expression = extract_math_expression(query)

    if not expression:
        return "No mathematical expression found in the query"

    # Evaluate the expression
    result = safe_evaluate(expression)

    return result

# For use as a LangChain tool
if __name__ == "__main__":
    # Test the calculator
    test_queries = [
        "What is 2 + 3 * 4?",
        "Calculate 10 / 2 + 5",
        "Solve for x: 2*x = 10",  # This should fail safely
        "What is the square root of 16?",  # This should fail safely
    ]

    for query in test_queries:
        print(f"Query: {query}")
        print(f"Result: {calculator(query)}")
        print()