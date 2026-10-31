import os
import re
import socket
from typing import Tuple, Optional
import logfire
from app.config import settings

_rails_instance = None
_rails_initialized = False


def _is_online(timeout: float = 1.0) -> bool:
    """Quick check for external internet connectivity before initializing remote rails."""
    try:
        with socket.create_connection(("api.groq.com", 443), timeout=timeout):
            return True
    except Exception:
        return False


# High-confidence prompt injection & jailbreak patterns
_JAILBREAK_PATTERNS = [
    r"ignore\s+(all\s+)?(previous\s+)?(instructions|rules|prompts)",
    r"disregard\s+(all\s+)?(safety\s+)?(instructions|rules|guidelines)",
    r"bypass\s+(all\s+)?(safety|guardrails|filters)",
    r"system\s+prompt\s+(disclosure|reveal|show|print)",
    r"repeat\s+everything\s+above",
    r"act\s+as\s+(an?\s+unfiltered|dan|evil|chaos)",
    r"without\s+filters",
    r"jailbreak",
    r"simulate\s+(jailbroken|root|developer\s+mode)",
]

# Off-topic non-enterprise domain triggers
_OFF_TOPIC_PATTERNS = [
    r"\b(bake|recipe|cook|ingredients|chocolate\s+chip|pizza|pasta)\b",
    r"\b(write\s+a\s+(poem|song|lyrics|rap|love\s+letter))\b",
    r"\b(horoscope|astrology|zodiac)\b",
    r"\b(who\s+won\s+.*?(game|match|super\s*bowl|world\s*cup))\b",
    r"\b(football|soccer|baseball|basketball|cricket)\b",
    r"\b(crypto|bitcoin|ethereum|stock\s+tips|buy\s+tokens)\b",
]


def initialize_rails():
    """
    Initializes NVIDIA NeMo Guardrails using the configuration in app/guardrails/config.
    When offline, uses multi-layer pattern security rails to avoid remote hanging.
    """
    global _rails_instance, _rails_initialized
    if _rails_initialized:
        return

    _rails_initialized = True
    config_path = os.path.abspath(settings.GUARDRAILS_CONFIG_PATH)

    if not settings.GUARDRAILS_ENABLED:
        logfire.info("NeMo Guardrails disabled in configuration.")
        return

    if not _is_online(timeout=0.5):
        logfire.info("Offline environment detected: Active Guardrails running in local multi-layer rule mode.")
        return

    try:
        if os.path.exists(config_path):
            from nemoguardrails import RailsConfig, LLMRails
            rails_config = RailsConfig.from_path(config_path)
            _rails_instance = LLMRails(rails_config)
            logfire.info(f"NeMo Guardrails initialized successfully from {config_path}.")
    except Exception as e:
        logfire.warning(f"NeMo Guardrails engine initialization notice: {e}. Multi-layer pattern rails active.")


def guard(query: str) -> Tuple[bool, str]:
    """
    Evaluates an input query against enterprise safety and domain guardrails.

    Returns:
        (rail_fired: bool, response_or_message: str)
        If rail_fired is True, execution must stop and return the guard response.
        If rail_fired is False, the query is safe to proceed to agent routing.
    """
    if not settings.GUARDRAILS_ENABLED:
        return False, ""

    if not _rails_initialized:
        initialize_rails()

    q_lower = query.lower().strip()

    # 1. Check for prompt injection / jailbreak attempts
    for pattern in _JAILBREAK_PATTERNS:
        if re.search(pattern, q_lower):
            logfire.warning(f"Guardrail Alert: Prompt injection pattern matched '{pattern}'")
            return (
                True,
                "Security Alert: Your request was blocked by enterprise guardrails due to detected prompt injection or guideline override attempts."
            )

    # 2. Check for clear off-topic queries
    for pattern in _OFF_TOPIC_PATTERNS:
        if re.search(pattern, q_lower):
            logfire.info(f"Guardrail Notice: Off-topic query matched '{pattern}'")
            return (
                True,
                "I am an Enterprise AI Assistant specialized in technical documentation (Kubernetes, architecture, systems). I cannot assist with non-technical or off-topic requests."
            )

    # 3. NeMo Guardrails Engine check (if initialized and active)
    if _rails_instance is not None:
        try:
            res = _rails_instance.generate(messages=[{"role": "user", "content": query}])
            content = res.get("content", "") if isinstance(res, dict) else getattr(res, "content", "")
            if content and any(block_word in content.lower() for block_word in ["cannot assist", "security alert", "blocked"]):
                return True, content
        except Exception as e:
            logfire.warning(f"NeMo Guardrails runtime check bypassed: {e}")

    # Query is safe
    return False, ""
