"""Hugging Face local-model judge backend."""

from __future__ import annotations

import logging
import time
from typing import Any

from src.judges.base import BaseJudge

logger = logging.getLogger(__name__)


class HFJudge(BaseJudge):
    """Judge backed by a local Hugging Face text-generation model."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        do_sample: bool = False,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, **kwargs)
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.top_p = top_p
        self._pipeline = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        from transformers import pipeline as hf_pipeline

        model_kwargs: dict[str, Any] = {}
        if self.load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        elif self.load_in_8bit:
            model_kwargs["load_in_8bit"] = True

        logger.info("Loading HF pipeline for %s (device=%s)", self.model_name, self.device)
        self._pipeline = hf_pipeline(
            "text-generation",
            model=self.model_name,
            device_map=self.device if self.device != "cpu" else None,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
        return self._pipeline

    def generate(self, prompt: str, **kwargs: Any) -> dict:
        pipe = self._load_pipeline()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": kwargs.get("max_new_tokens", self.max_new_tokens),
            "do_sample": kwargs.get("do_sample", self.do_sample),
            "return_full_text": False,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = kwargs.get("temperature", self.temperature)
            gen_kwargs["top_p"] = kwargs.get("top_p", self.top_p)

        try:
            t0 = time.time()
            outputs = pipe(prompt, **gen_kwargs)
            latency = time.time() - t0
            text = outputs[0]["generated_text"].strip()
            return {"text": text, "raw": outputs, "latency": latency}
        except Exception as e:
            logger.error("HF generation failed: %s", e)
            return {"text": f"HF generation error: {e}", "raw": None, "latency": 0.0}
