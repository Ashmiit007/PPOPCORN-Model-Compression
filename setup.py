"""Compatibility shim. Project metadata lives in ``pyproject.toml``; this file
exists so editable installs (``pip install -e .``) also work on older pip
versions that don't support PEP 660 with a setuptools-only pyproject."""

from setuptools import setup

setup()
