"""The assistant: a rule-based model recommender, and an optional language model grounded in NLD-Lab's results."""
from .actions import Action, parse_actions, strip_actions, train_config, validate
from .context import build_context
from .llm import Backend, FakeBackend, LLMError, make_backend, ollama_models
from .prompts import QUICK_PROMPTS, SYSTEM_PROMPT, full_system_prompt
from .recommend import Recommendation, SystemFeatures, explain, recommend, system_features

__all__ = ["Action", "Backend", "FakeBackend", "LLMError", "QUICK_PROMPTS", "Recommendation", "SYSTEM_PROMPT",
           "SystemFeatures", "build_context", "explain", "full_system_prompt", "make_backend", "ollama_models",
           "parse_actions", "recommend", "strip_actions", "system_features", "train_config", "validate"]
