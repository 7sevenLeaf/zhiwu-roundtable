"""Unified `zhiwu-roundtable` ASGI entrypoint backed exclusively by the v4.0.0 Butler Host Agent.

`https://github.com/7sevenLeaf/zhiwu-roundtable` (`scripts/dev.py`) launches:
    uvicorn collab_mas.frontend_api:create_app --factory --host 127.0.0.1 --port 8000

This module binds that entrypoint directly to our latest Butler Host Agent backend
(`collab_mas.api:create_app`), preserving the full Butler architecture (`ButlerHostAgent`,
12 research points, 6 gap fixes, pluggable `DomainPack`, and all curated/v1.16/YAML personas)
with 100% `/api/v1` contract alignment.
"""
from __future__ import annotations

from .api import create_app

__all__ = ["create_app"]
