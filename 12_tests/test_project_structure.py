from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_databricks_folder():
    assert (ROOT / "03_databricks").is_dir()


def test_data_folder():
    assert (ROOT / "02_data").is_dir()


def test_data_quality_folder():
    assert (ROOT / "06_data_quality_governance").is_dir()


def test_devops_folder():
    assert (ROOT / "11_devops").is_dir()


def test_ci_workflow_exists():
    assert (ROOT / ".github/workflows/ci.yml").is_file()


def test_readme_exists():
    assert (ROOT / "README.md").is_file()
