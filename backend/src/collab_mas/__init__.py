"""
collab_mas: Adaptive Multi-Model Collaborative & Self-Correcting Multi-Agent System.
Grounded in 11 peer-reviewed multi-agent LLM papers (docs/papers/design_takeaways.md).
"""
__version__ = "2.0.0"
from .student_admissions_backend import BackendSession, StudentAdmissionsBackend

__all__ = ["BackendSession", "StudentAdmissionsBackend"]
