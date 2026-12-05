# -*- coding: utf-8 -*-
"""
Configuration settings for GeoAgent plugin.
"""

# debug
DEBUG_MODE = False

# Logging configuration
SHOW_DEBUG_LOGS = True  # Whether to show DEBUG level messages in the UI
MAX_LOG_LINES = 1000  # Maximum number of lines to display in the log viewer

# Model configurations
SUPPORTED_MODELS = {
    "Ollama": {
        "type": "ollama",
        "default_url": "http://localhost:11434",
        "default_model": "llama3.2:3b",
        "requires_api_key": False,
    },
    "OpenAI": {
        "type": "openai",
        "default_model": "gpt-5",
        "requires_api_key": True,
    },
    "Gemini": {
        "type": "google",
        "default_model": "gemini-3-flash-preview",
        "requires_api_key": True,
    },
    "Anthropic": {
        "type": "anthropic",
        "default_model": "claude-sonnet-5",
        "requires_api_key": True,
    },
}

# Default model
DEFAULT_MODEL = "Ollama"

# Ollama context window (num_ctx), in tokens. Ollama's own default is a few
# thousand tokens and it silently drops the start of longer prompts; GeoAgent's
# parameter and algorithm-selection prompts are often longer than that.
DEFAULT_OLLAMA_NUM_CTX = 16384

# Temperature settings
DEFAULT_TEMPERATURE = 0.2
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.0

# Token settings
DEFAULT_MAX_TOKENS = 3000
MAX_ALLOWED_TOKENS = 100000

# Chat history
MAX_HISTORY_LENGTH = 10

# Message display duration (in seconds)
QGIS_MESSAGE_DURATION = 5
