"""Few-shot tabular feature engineering using FeatLLM-inspired rule ensembles."""
from .featllm import FeatLLMClassifier, few_shot_feature_engineering, make_openai_llm

__all__ = ["FeatLLMClassifier", "few_shot_feature_engineering", "make_openai_llm"]
