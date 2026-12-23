import pytest

from claimlens.retry import retry


class Flaky:
    def __init__(self, failures: int, error: type[Exception] = ValueError) -> None:
        self.failures = failures
        self.error = error
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("boom")
        return "ok"


def make(flaky: Flaky, attempts: int, delays: list[float]) -> str:
    wrapped = retry(
        max_attempts=attempts,
        base_delay=1.0,
        exceptions=(ValueError,),
        sleep=delays.append,
    )(flaky)
    return wrapped()


def test_succeeds_first_time_without_sleeping() -> None:
    delays: list[float] = []
    flaky = Flaky(failures=0)
    assert make(flaky, 3, delays) == "ok"
    assert flaky.calls == 1
    assert delays == []


def test_succeeds_on_third_try_and_delays_double() -> None:
    delays: list[float] = []
    flaky = Flaky(failures=2)
    assert make(flaky, 3, delays) == "ok"
    assert flaky.calls == 3
    assert len(delays) == 2
    assert 1.0 <= delays[0] <= 2.0
    assert 2.0 <= delays[1] <= 3.0


def test_gives_up_and_raises_last_error() -> None:
    delays: list[float] = []
    flaky = Flaky(failures=10)
    with pytest.raises(ValueError, match="boom"):
        make(flaky, 3, delays)
    assert flaky.calls == 3
    assert len(delays) == 2


def test_ignores_exceptions_not_listed() -> None:
    delays: list[float] = []
    flaky = Flaky(failures=1, error=KeyError)
    with pytest.raises(KeyError):
        make(flaky, 3, delays)
    assert flaky.calls == 1
    assert delays == []


def test_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        retry(max_attempts=0, base_delay=1.0, exceptions=(ValueError,))
