import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

AGENT_DIR = ROOT / "09_langgraph_agent"
APP_DIR = ROOT / "10_application"

AGENT_FILES = sorted(AGENT_DIR.rglob("*.py"))
APP_FILES = sorted(APP_DIR.rglob("*.py"))


def test_agent_directory_exists():
    assert AGENT_DIR.is_dir()


def test_application_directory_exists():
    assert APP_DIR.is_dir()


def test_agent_python_files_exist():
    assert AGENT_FILES


def test_application_python_files_exist():
    assert APP_FILES


@pytest.mark.parametrize("file", AGENT_FILES)
def test_agent_python_syntax(file):
    source = file.read_text(encoding="utf-8-sig")
    ast.parse(source, filename=str(file))


@pytest.mark.parametrize("file", APP_FILES)
def test_application_python_syntax(file):
    source = file.read_text(encoding="utf-8-sig")
    ast.parse(source, filename=str(file))


def test_application_configuration_exists():
    assert (APP_DIR / "app.yaml").is_file()


def test_application_requirements_exist():
    assert (APP_DIR / "requirements.txt").is_file()