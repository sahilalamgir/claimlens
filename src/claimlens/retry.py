import random
import time
from collections.abc import Callable
from functools import wraps


def retry[**P, R](
    max_attempts: int,
    base_delay: float,
    exceptions: tuple[type[Exception], ...],
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts - 1:
                        raise
                    sleep(base_delay * 2**attempt + random.uniform(0, base_delay))
            raise AssertionError("unreachable")

        return wrapper

    return decorator
