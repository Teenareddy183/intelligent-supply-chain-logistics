from pathlib import Path
import ast

import pytest


ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "07_machine_learning"

ML_NOTEBOOKS = [
    "01_ML_Data_Exploration.py",
    "02_ML_Dataset_Preparation.py",
    "03_Exploratory_Data_Analysis.py",
    "04_Feature_Engineering.py",
    "05_Feature_Selection_and_Data_Splittin.py",
    "06_Model_Training.py",
    "07_Final_Model_Evaluation.py",
    "08_MLflow_Tracking_and_Registration.py",
    "09_Shipment_Risk_Evaluation.py",
]


@pytest.mark.parametrize("notebook", ML_NOTEBOOKS)
def test_ml_notebook_exists(notebook):
    assert (ML_DIR / notebook).is_file()


@pytest.mark.parametrize("notebook", ML_NOTEBOOKS)
def test_ml_notebook_not_empty(notebook):
    assert (ML_DIR / notebook).stat().st_size > 0


@pytest.mark.parametrize("notebook", ML_NOTEBOOKS)
def test_ml_notebook_valid_syntax(notebook):
    source = (ML_DIR / notebook).read_text(encoding="utf-8")
    ast.parse(source)


@pytest.mark.parametrize("notebook", ML_NOTEBOOKS)
def test_databricks_notebook_header(notebook):
    source = (ML_DIR / notebook).read_text(encoding="utf-8")
    assert source.startswith("# Databricks notebook source")