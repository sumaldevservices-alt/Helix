"""Curated, built-in Agent Skills available to install with Helix."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SkillTemplate:
    name: str
    description: str
    prerequisites: Tuple[str, ...]
    body: str

    def to_skill_md(self) -> str:
        return (
            f"---\nname: {self.name}\n"
            f"description: {json.dumps(self.description, ensure_ascii=False)}\n"
            f"---\n\n{self.body.strip()}\n"
        )


SKILL_LIBRARY: Dict[str, SkillTemplate] = {
    "code-review": SkillTemplate(
        name="code-review",
        description="Review a change for concrete correctness, reliability, and maintainability issues.",
        prerequisites=("Read access to the project files; no external packages required.",),
        body="""# Code review

Review the requested change, not unrelated code. First inspect the diff and nearby callers, tests, and project conventions. Trace each concern to the affected behavior rather than guessing from names.

Report only actionable findings, ordered by severity. For each, include the file and line, the condition that triggers it, the user-visible impact, and a focused fix. Distinguish confirmed defects from questions or suggestions. If no significant issues are found, say so and mention what you did not verify. Do not edit files unless asked.""",
    ),
    "debugging": SkillTemplate(
        name="debugging",
        description="Find the cause of a reported failure and make the smallest verified fix.",
        prerequisites=("A reproducible symptom or error; shell commands are optional and require shell access to be enabled.",),
        body="""# Debugging workflow

1. Restate the failing behavior and identify the smallest relevant code path.
2. Reproduce it with the existing test or a focused check. If reproduction is unavailable, state the assumption you are testing.
3. Follow the inputs and state through the code until the failure mechanism is clear; avoid changing code based only on the error message.
4. Make the smallest change that fixes the cause without weakening existing behavior.
5. Run the focused check, then relevant broader tests when practical. Report the cause, change, and verification; call out checks that could not run.

Do not hide a failure by swallowing errors or loosening assertions.""",
    ),
    "test-authoring": SkillTemplate(
        name="test-authoring",
        description="Add focused tests that capture expected behavior and important edge cases.",
        prerequisites=("An existing test suite or project test conventions; running commands requires enabled shell access.",),
        body="""# Test authoring

Inspect the implementation and neighboring tests before choosing the test location and style. Cover the requested behavior through public interfaces where practical, including a representative success case and the most important boundary or failure case. Keep fixtures isolated and deterministic; do not make real network calls or depend on machine-specific state.

Use descriptive test names and assert outcomes, not incidental implementation details. Run the new tests and relevant existing tests when possible. Avoid adding a dependency or changing production behavior solely to make a test pass.""",
    ),
    "documentation": SkillTemplate(
        name="documentation",
        description="Write accurate, task-focused project documentation and examples.",
        prerequisites=("Read access to the relevant source and existing documentation.",),
        body="""# Documentation workflow

Read the implementation and current docs before editing. Describe behavior that the code actually supports; verify command names, defaults, paths, and configuration precedence from source. Put the shortest working example near the explanation, and mention prerequisites, important safety boundaries, and common failure cases when relevant.

Match the project's existing terminology and format. Keep changes scoped to the requested feature, update related navigation or command references, and remove stale instructions only when they directly conflict. Never include real credentials, private data, or invented API behavior.""",
    ),
    "security-review": SkillTemplate(
        name="security-review",
        description="Look for exploitable security weaknesses and explain practical mitigations.",
        prerequisites=("Read access to the relevant code and configuration; use test data, never live secrets.",),
        body="""# Security review

Trace untrusted input through trust boundaries to sensitive operations. Check authentication and authorization separately, as well as path and command handling, injection, secret exposure, unsafe defaults, and error/log output where applicable. Confirm findings against the actual call path and existing protections.

For each concrete issue, state severity, preconditions, a plausible impact, and a focused mitigation with file and line references. Do not report generic best-practice advice as a vulnerability. Do not run destructive payloads or access real secrets. If the review finds no confirmed issue, say what areas were examined and any limits.""",
    ),
    "web-research": SkillTemplate(
        name="web-research",
        description="Research a question using authoritative web sources and traceable evidence.",
        prerequisites=("Network access and source URLs; Helix fetches provided URLs but does not include web search.",),
        body="""# Web research

Break the question into claims that need evidence. Use URLs supplied by the user or a search method available in the current environment to find primary sources such as official documentation, standards, papers, or announcements; use reputable secondary sources for context. Open and read the sources rather than relying on snippets. Compare dates and versions, and seek independent confirmation for important claims.

Write a concise synthesis that answers the question directly. Link each material factual claim to its source, distinguish source statements from your inference, and call out conflicts, uncertainty, and information that may have changed. Do not invent citations or imply that an unread source supports a claim.""",
    ),
    "decision-brief": SkillTemplate(
        name="decision-brief",
        description="Compare options against explicit criteria and produce a practical recommendation.",
        prerequisites=("A decision question and any known constraints; research is optional.",),
        body="""# Decision brief

Clarify the decision, constraints, and what success means. Compare only viable options against explicit criteria such as cost, capability, risk, effort, and reversibility. Separate known facts, estimates, and assumptions; research claims that are important or likely to have changed.

Present the strongest trade-offs in a compact comparison, then recommend one option and explain why it best fits the stated priorities. Identify the main downside, what evidence could change the recommendation, and any decision the user still needs to make. Do not present a subjective ranking as an objective fact.""",
    ),
}

SKILL_BUNDLES: Dict[str, Dict[str, object]] = {
    "starter": {
        "description": "Core skills for reviewing, debugging, testing, and documenting a codebase.",
        "skills": ("code-review", "debugging", "test-authoring", "documentation"),
    },
    "engineering": {
        "description": "The starter set plus a focused security review workflow.",
        "skills": ("code-review", "debugging", "test-authoring", "documentation", "security-review"),
    },
    "research": {
        "description": "Source-backed research and structured decision support.",
        "skills": ("web-research", "decision-brief"),
    },
    "complete": {
        "description": "Every skill in the built-in library.",
        "skills": tuple(SKILL_LIBRARY),
    },
}
