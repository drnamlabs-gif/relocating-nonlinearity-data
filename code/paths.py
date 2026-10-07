"""Locations inside the repository.

Resolved from the location of this file rather than from the working directory,
so every script runs the same way from anywhere and on any machine. Set
GPONL_RESULTS to read or write runs somewhere other than the repository, for
instance on a cluster filesystem.
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
RESULTS = os.environ.get("GPONL_RESULTS", os.path.join(ROOT, "results"))
FIGURES = os.path.join(ROOT, "paper", "figures")
TABLES = os.path.join(ROOT, "tables")
