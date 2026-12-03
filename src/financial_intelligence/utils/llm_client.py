
import logging
from time import perf_counter
from typing import TypeVar

from google import genai
from google.genai import types, errors
from pydantic import BaseModel

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
    before_sleep_log,
)

from financial_intelligence.utils.config import (
    GEMINI_API_KEY,
)


logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _is_retryable_error(error: BaseException) -> bool:
    return (
        isinstance(error, errors.APIError)
        and error.code in {
            429, 500, 502, 503, 504
        }
    )


class GeminiClient:

    def __init__(self, api_key: str | None = None):

        api_key = api_key or GEMINI_API_KEY

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured"
            )

        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=120_000,
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(
            multiplier=10,
            min=10,
            max=120,
        ),
        before_sleep=before_sleep_log(
            logger,
            logging.WARNING,
        ),
        reraise=True,
    )
    def _generate(
        self,
        prompt: str,
        model: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:

        start = perf_counter()

        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )

        latency_ms = (
            perf_counter() - start
        ) * 1000

        usage = response.usage_metadata

        logger.info(
            "Model=%s | Latency=%.2f ms | "
            "Input tokens=%s | Output tokens=%s | "
            "Thinking tokens=%s | Total tokens=%s",
            model,
            latency_ms,
            usage.prompt_token_count if usage else None,
            usage.candidates_token_count if usage else None,
            usage.thoughts_token_count if usage else None,
            usage.total_token_count if usage else None,
        )

        return response

    def generate_text(
        self,
        prompt: str,
        model: str,
        temperature: float = 1.0,
        max_output_tokens: int = 4096,
    ) -> str:

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        response = self._generate(
            prompt=prompt,
            model=model,
            config=config,
        )

        if not response.text:
            raise ValueError(
                "Model returned an empty text response"
            )

        return response.text

    def generate_structured(
        self,
        prompt: str,
        model: str,
        schema: type[T],
        temperature: float = 1.0,
        max_output_tokens: int = 4096,
    ) -> T:

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )

        response = self._generate(
            prompt=prompt,
            model=model,
            config=config,
        )

        if not response.text:
            raise ValueError(
                "Model returned an empty structured response"
            )

        return schema.model_validate_json(
            response.text
        )


    def count_tokens(
        self,
        prompt: str,
        model: str,
    ) -> int:
        """Return the model's input token count for the prompt."""
        response = self._client.models.count_tokens(
            model=model,
            contents=prompt,
        )

        if response.total_tokens is None:
            raise ValueError("Model returned no token count")

        return response.total_tokens

    def close(self) -> None:
        self._client.close()
