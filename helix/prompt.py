"""Build the full Helix system prompt from settings, context, memory and skills."""

from __future__ import annotations

from pathlib import Path
from typing import List

from helix.memory import Memory, context_files
from helix.skills import Skill, catalog_prompt


def build_system(
    base: str, workspace: Path, memory: Memory, skills: List[Skill]
) -> str:
    """Combine the base prompt with context files, memory notes and skills."""
    parts = [base.strip()]
    context = context_files(workspace)
    if context:
        parts.append(context)
    notes = memory.prompt()
    if notes:
        parts.append(notes)
    catalog = catalog_prompt(skills)
    if catalog:
        parts.append(catalog)
    return "\n\n".join(part for part in parts if part)
