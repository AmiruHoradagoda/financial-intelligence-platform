from unittest.mock import Mock, patch

import pytest
from pydantic import BaseModel

from financial_intelligence.utils.llm_client import (
    GeminiClient,
)


class SampleResponse(BaseModel):
    message: str


def test_generate_text():

    with patch(
        "financial_intelligence.utils.llm_client.genai.Client"
    ) as mock_client:

        mock_client.return_value.models.generate_content.return_value = (
            Mock(
                text="Hello AI",
                usage_metadata=None,
            )
        )

        llm = GeminiClient(api_key="test-key")

        result = llm.generate_text(
            prompt="Say hello",
            model="test-model",
        )

        assert result == "Hello AI"

        mock_client.return_value.models.generate_content.assert_called_once()


def test_generate_structured():

    with patch(
        "financial_intelligence.utils.llm_client.genai.Client"
    ) as mock_client:

        mock_client.return_value.models.generate_content.return_value = (
            Mock(
                text='{"message": "Hello AI"}',
                usage_metadata=None,
            )
        )

        llm = GeminiClient(api_key="test-key")

        result = llm.generate_structured(
            prompt="Say hello",
            model="test-model",
            schema=SampleResponse,
        )

        assert isinstance(result, SampleResponse)
        assert result.message == "Hello AI"


@pytest.mark.parametrize("total_tokens", [0, 12])
def test_count_tokens(total_tokens):
    with patch(
        "financial_intelligence.utils.llm_client.genai.Client"
    ) as mock_client:
        count_tokens = mock_client.return_value.models.count_tokens
        count_tokens.return_value = Mock(total_tokens=total_tokens)

        llm = GeminiClient(api_key="test-key")

        assert llm.count_tokens("Say hello", "test-model") == total_tokens
        count_tokens.assert_called_once_with(
            model="test-model", contents="Say hello"
        )


def test_count_tokens_missing_count():
    with patch(
        "financial_intelligence.utils.llm_client.genai.Client"
    ) as mock_client:
        mock_client.return_value.models.count_tokens.return_value = Mock(
            total_tokens=None
        )
        llm = GeminiClient(api_key="test-key")

        with pytest.raises(ValueError, match="Model returned no token count"):
            llm.count_tokens("Say hello", "test-model")
