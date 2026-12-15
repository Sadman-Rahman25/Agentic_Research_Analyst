"""Central config. Loads .env and exposes typed constants.

Keep all magic strings (model names, defaults, paths) here so swapping
providers or tuning limits is a one-file change.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once at import time
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# --- API keys ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "agentic-research-analyst")

# --- Models ---
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant on
# 16 Aug 2026 ("model_decommissioned"), which broke every agent. These are
# Groq's recommended replacements. Retired names that may still be set in
# .env or Streamlit secrets are translated so old config keeps working.
_RETIRED_GROQ_MODELS = {
    "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    "llama-3.1-70b-versatile": "openai/gpt-oss-120b",
    "llama3-70b-8192": "openai/gpt-oss-120b",
    "llama-3.1-8b-instant": "openai/gpt-oss-20b",
    "llama3-8b-8192": "openai/gpt-oss-20b",
    "qwen/qwen3-32b": "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct": "openai/gpt-oss-120b",
}


def _groq_model(env_var: str, default: str) -> str:
    name = (os.getenv(env_var) or default).strip()
    return _RETIRED_GROQ_MODELS.get(name, name)


GROQ_MODEL: str = _groq_model("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FAST_MODEL: str = _groq_model("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
# gpt-oss models reason before answering; "low" keeps latency close to the
# old Llama setup. One of: low | medium | high.
GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "low")
DEFAULT_LLM_PROVIDER: str = os.getenv("DEFAULT_LLM_PROVIDER", "gemini")

# --- Rate limiting ---
# Gemini 2.5 Flash free tier RPM is somewhere between 10-15 depending on the
# December 2025 quota changes. Cap concurrency conservatively and verify
# real limits in AI Studio for your project.
GEMINI_MAX_CONCURRENT_CALLS: int = int(os.getenv("GEMINI_MAX_CONCURRENT_CALLS", "5"))

# --- Paths ---
PROJECT_ROOT: Path = _PROJECT_ROOT
CACHE_DIR: Path = _PROJECT_ROOT / os.getenv("CACHE_DIR", ".cache")
TRACE_DIR: Path = _PROJECT_ROOT / "trace_logs"

# Ensure runtime directories exist
CACHE_DIR.mkdir(exist_ok=True)
TRACE_DIR.mkdir(exist_ok=True)


def assert_required_keys() -> None:
    """Raise if any critical key is missing. Call this from app entry points."""
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not TAVILY_API_KEY:
        missing.append("TAVILY_API_KEY")
    if not GITHUB_TOKEN:
        missing.append("GITHUB_TOKEN")
    if missing:
        raise RuntimeError(
            f"Missing required env vars: {', '.join(missing)}. "
            f"Copy .env.example to .env and fill them in."
        )
