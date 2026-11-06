"""RedactOR -- clinical / psychiatry text de-identification.

A reimplementation of the text De-ID part of "RedactOR: An LLM-Powered
Framework for Automatic Clinical Data De-Identification" (arXiv:2505.18380).
Audio De-ID and the Auto Relexicalizer are out of scope for this package.
"""

from .config import RedactORConfig
from .entities import (
    CLINICAL_PROFILE,
    I2B2_CATEGORIES,
    PRODUCTION_PROFILE,
    EntityRegistry,
    EntityType,
    get_profile,
)
from .extractor import AutoDeID, FactDictionary
from .llm import DeterministicDeIDEngine, LLMClient, OpenAIClient
from .pipeline import DeidResult, RedactOR
from .processor import DataProcessor, RecordResult, pseudonymize
from .schema import FieldRule, Schema, SchemaIdentifier, SchemaRegistry

__version__ = "0.1.0"

__all__ = [
    "RedactOR",
    "RedactORConfig",
    "DeidResult",
    "AutoDeID",
    "FactDictionary",
    "DataProcessor",
    "RecordResult",
    "pseudonymize",
    "Schema",
    "FieldRule",
    "SchemaRegistry",
    "SchemaIdentifier",
    "EntityType",
    "EntityRegistry",
    "get_profile",
    "CLINICAL_PROFILE",
    "PRODUCTION_PROFILE",
    "I2B2_CATEGORIES",
    "LLMClient",
    "OpenAIClient",
    "DeterministicDeIDEngine",
]
