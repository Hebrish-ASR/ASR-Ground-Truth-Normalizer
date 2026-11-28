"""gtnorm: a ground-truth text normaliser and validator for ASR training transcripts."""
from .core import check, fix, rules

__version__ = "0.1.0"
__all__ = ["check", "fix", "rules", "__version__"]
