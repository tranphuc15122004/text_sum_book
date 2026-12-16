"""Shared Core adapters, RL protocol helpers, and lightweight verification for BookSum v3.5."""

from src.core.config import BookSumV3Config
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient, RequestError
from src.core.verifier import VerificationResult, verify_conclusion_binary, verify_summary

__all__ = [
    "BookSumV3Config",
    "ContextLengthError",
    "DualProtocolVLLMClient",
    "RequestError",
    "VerificationResult",
    "verify_conclusion_binary",
    "verify_summary",
]
