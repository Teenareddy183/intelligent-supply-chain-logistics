import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT / "08_rag_assistant"
NOTEBOOKS = sorted(RAG_DIR.glob("*.py"))


def test_rag_notebooks_exist():
    assert NOTEBOOKS
    assert (RAG_DIR / "00_RAG_Core.py").is_file()
    assert (RAG_DIR / "08_RAG_Evaluation.py").is_file()


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_not_empty(notebook):
    assert notebook.stat().st_size > 0


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_syntax(notebook):
    ast.parse(notebook.read_text(encoding="utf-8"))


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_header(notebook):
    assert notebook.read_text(
        encoding="utf-8"
    ).startswith("# Databricks notebook source")


def test_rag_core_dependency():
    evaluation = RAG_DIR / "08_RAG_Evaluation.py"

    assert "# MAGIC %run ./00_RAG_Core" in evaluation.read_text(
        encoding="utf-8"
    )