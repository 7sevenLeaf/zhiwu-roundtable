"""Pluggable interview domain packs separating the generic Butler/Host kernel from vertical domains."""
from __future__ import annotations

from .academic_planning import AcademicPlanningDomainPack, build_academic_planning_domain_pack
from .base import (
    DomainPack,
    DomainPackRegistry,
    DomainScenarioSpec,
    DomainSlotSpec,
    DomainTopicSpec,
    GenericInterviewDomainPack,
    get_domain_registry,
)

__all__ = [
    "AcademicPlanningDomainPack",
    "DomainPack",
    "DomainPackRegistry",
    "DomainScenarioSpec",
    "DomainSlotSpec",
    "DomainTopicSpec",
    "GenericInterviewDomainPack",
    "build_academic_planning_domain_pack",
    "get_domain_registry",
]
