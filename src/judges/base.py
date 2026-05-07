"""Abstract base class for all judge backends."""

from __future__ import annotations

import abc
from typing import Any


class BaseJudge(abc.ABC):
    """Interface that every judge backend must implement."""

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.config = kwargs

    @abc.abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> dict:
        """Send a prompt and return {"text": str, "raw": Any, "latency": float}.

        Implementations must handle retries and errors internally
        and always return this dict structure. On failure, ``text``
        should be the error message and the caller inspects it.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name!r})"
