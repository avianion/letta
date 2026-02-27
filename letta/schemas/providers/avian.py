from typing import Literal

from openai import AsyncOpenAI, AuthenticationError, PermissionDeniedError
from pydantic import Field

from letta.errors import ErrorCode, LLMAuthenticationError, LLMError, LLMPermissionDeniedError
from letta.log import get_logger
from letta.schemas.enums import ProviderCategory, ProviderType
from letta.schemas.llm_config import LLMConfig
from letta.schemas.providers.openai import OpenAIProvider

logger = get_logger(__name__)

# Avian model catalog with known context windows and max output tokens
AVIAN_MODEL_CONFIGS = {
    "deepseek/deepseek-v3.2": {"context_window": 164000, "max_output_tokens": 65000},
    "moonshotai/kimi-k2.5": {"context_window": 131000, "max_output_tokens": 8000},
    "z-ai/glm-5": {"context_window": 131000, "max_output_tokens": 16000},
    "minimax/minimax-m2.5": {"context_window": 1000000, "max_output_tokens": 1000000},
}

DEFAULT_CONTEXT_WINDOW = 128000
DEFAULT_MAX_OUTPUT_TOKENS = 16384


class AvianProvider(OpenAIProvider):
    """
    Avian provider - https://avian.io/

    Avian is an OpenAI-compatible LLM API gateway providing access to
    frontier models (DeepSeek, Kimi, GLM, MiniMax) at competitive pricing.
    """

    provider_type: Literal[ProviderType.avian] = Field(ProviderType.avian, description="The type of the provider.")
    provider_category: ProviderCategory = Field(ProviderCategory.base, description="The category of the provider (base or byok)")
    api_key: str | None = Field(None, description="API key for the Avian API.", deprecated=True)
    base_url: str = Field("https://api.avian.io/v1", description="Base URL for the Avian API.")

    async def check_api_key(self):
        """Check if the API key is valid by making a test request to the Avian API."""
        api_key = await self.api_key_enc.get_plaintext_async() if self.api_key_enc else None
        if not api_key:
            raise ValueError("No API key provided")

        try:
            client = AsyncOpenAI(api_key=api_key, base_url=self.base_url)
            await client.models.list()
        except AuthenticationError as e:
            raise LLMAuthenticationError(message=f"Failed to authenticate with Avian: {e}", code=ErrorCode.UNAUTHENTICATED)
        except PermissionDeniedError as e:
            raise LLMPermissionDeniedError(message=f"Permission denied by Avian: {e}", code=ErrorCode.PERMISSION_DENIED)
        except AttributeError as e:
            if "_set_private_attributes" in str(e):
                raise LLMError(
                    message=f"Avian endpoint at {self.base_url} returned an unexpected non-JSON response. Verify the base URL and API key.",
                    code=ErrorCode.INTERNAL_SERVER_ERROR,
                )
            raise LLMError(message=f"{e}", code=ErrorCode.INTERNAL_SERVER_ERROR)
        except Exception as e:
            raise LLMError(message=f"{e}", code=ErrorCode.INTERNAL_SERVER_ERROR)

    def get_model_context_window_size(self, model_name: str) -> int | None:
        """Get the context window size for an Avian model."""
        config = AVIAN_MODEL_CONFIGS.get(model_name)
        if config:
            return config["context_window"]
        return DEFAULT_CONTEXT_WINDOW

    def get_default_max_output_tokens(self, model_name: str) -> int:
        """Get the default max output tokens for an Avian model."""
        config = AVIAN_MODEL_CONFIGS.get(model_name)
        if config:
            return config["max_output_tokens"]
        return DEFAULT_MAX_OUTPUT_TOKENS

    async def list_llm_models_async(self) -> list[LLMConfig]:
        """List available Avian LLM models."""
        from letta.llm_api.openai import openai_get_model_list_async

        api_key = await self.api_key_enc.get_plaintext_async() if self.api_key_enc else None
        response = await openai_get_model_list_async(self.base_url, api_key=api_key)
        data = response.get("data", response)

        configs = []
        for model in data:
            if "id" not in model:
                logger.warning(f"Avian model missing 'id' field: {model}")
                continue

            model_name = model["id"]
            context_window_size = self.get_model_context_window_size(model_name)

            configs.append(
                LLMConfig(
                    model=model_name,
                    model_endpoint_type="avian",
                    model_endpoint=self.base_url,
                    context_window=context_window_size,
                    handle=self.get_handle(model_name),
                    max_tokens=self.get_default_max_output_tokens(model_name),
                    provider_name=self.name,
                    provider_category=self.provider_category,
                )
            )

        return configs
