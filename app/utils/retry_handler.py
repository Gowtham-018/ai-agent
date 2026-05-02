"""
Retry handler for API calls with exponential backoff.
Handles rate limiting and quota errors gracefully.
"""

import time
import asyncio
from functools import wraps
from typing import Callable, Any, TypeVar
from google.genai.errors import ClientError

T = TypeVar('T')

def retry_with_backoff(max_retries: int = 3, initial_delay: float = 2.0):
    """
    Decorator for retrying function calls with exponential backoff.
    Handles RESOURCE_EXHAUSTED and rate limit errors from Google API.

    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds before first retry
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            delay = initial_delay
            last_error = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except ClientError as e:
                    error_code = getattr(e, 'code', None)

                    # Handle rate limiting and quota errors
                    if error_code in [429, 'RESOURCE_EXHAUSTED']:
                        last_error = e
                        if attempt < max_retries:
                            print(f"⏳ Rate limited. Retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})...")
                            time.sleep(delay)
                            delay *= 2  # Exponential backoff
                        else:
                            raise
                    else:
                        # Not a rate limit error, re-raise immediately
                        raise

            # If we exhausted retries, raise the last error
            if last_error:
                raise last_error

        return wrapper
    return decorator


def async_retry_with_backoff(max_retries: int = 3, initial_delay: float = 2.0):
    """
    Async version of retry_with_backoff decorator.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            delay = initial_delay
            last_error = None

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except ClientError as e:
                    error_code = getattr(e, 'code', None)

                    # Handle rate limiting and quota errors
                    if error_code in [429, 'RESOURCE_EXHAUSTED']:
                        last_error = e
                        if attempt < max_retries:
                            print(f"⏳ Rate limited. Retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})...")
                            await asyncio.sleep(delay)
                            delay *= 2  # Exponential backoff
                        else:
                            raise
                    else:
                        # Not a rate limit error, re-raise immediately
                        raise

            # If we exhausted retries, raise the last error
            if last_error:
                raise last_error

        return wrapper
    return decorator
