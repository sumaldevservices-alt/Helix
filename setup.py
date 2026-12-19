from setuptools import find_packages, setup

from helix import __version__


setup(
    name="helix-agent-cli",
    version=__version__,
    description="A multi-provider, tool-using AI agent for your terminal workspace",
    packages=find_packages(),
    python_requires=">=3.10",
    entry_points={"console_scripts": ["helix=helix.cli:main"]},
)
