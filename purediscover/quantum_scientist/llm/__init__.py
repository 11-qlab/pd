"""LLM layer for the quantum scientist.

Import order matters: groq_client is the leaf; grammar_proposer and
experiment_designer depend on it. If the file creation was done in the
wrong order, this file fails to import even when all submodules exist.
"""
try:
    from purediscover.quantum_scientist.llm.groq_client import (
        GroqClient, ask_groq, health_check,
    )
except ImportError as _e:
    raise ImportError(
        f"groq_client missing — create purediscover/quantum_scientist/llm/groq_client.py first ({_e})"
    )

try:
    from purediscover.quantum_scientist.llm.grammar_proposer import (
        propose_grammar_extension, test_and_adopt,
    )
except ImportError as _e:
    # Grammar proposer is optional — the pipeline still runs without it
    _llm_grammar_available = False
    propose_grammar_extension = None
    test_and_adopt = None
else:
    _llm_grammar_available = True

try:
    from purediscover.quantum_scientist.llm.experiment_designer import (
        propose_discriminating_experiment,
    )
except ImportError:
    propose_discriminating_experiment = None

__all__ = [
    "GroqClient", "ask_groq", "health_check",
    "propose_grammar_extension", "test_and_adopt",
    "propose_discriminating_experiment",
    "_llm_grammar_available",
]
