import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "11_devops" / "deployment_config.json"


def run_cli(arguments):
    return subprocess.run(
        ["databricks", *arguments],
        check=True,
        capture_output=True,
        text=True
    ).stdout


def deploy_notebooks():

    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)

    workspace_path = config["workspace_path"]
    notebooks = config["notebooks"]

    deployment_plan = []

    print("Validating deployment configuration...")

    # Preflight validation before changing any notebooks
    for notebook in notebooks:

        source = ROOT / notebook["source"]

        target = (
            f"{workspace_path}/{notebook['target']}"
        )

        if not source.is_file():
            raise FileNotFoundError(
                f"Source file not found: {source}"
            )

        source_code = source.read_text(
            encoding="utf-8-sig"
        )

        if not source_code.startswith(
            "# Databricks notebook source"
        ):
            raise RuntimeError(
                f"Not a Databricks source notebook: {source}"
            )

        status = json.loads(
            run_cli([
                "workspace",
                "get-status",
                target,
                "--output",
                "json"
            ])
        )

        if status.get("object_type") != "NOTEBOOK":
            raise RuntimeError(
                f"Target is not a notebook: {target}"
            )

        deployment_plan.append((source, target))

        print(f"Validated: {target}")

    print("All deployment paths validated.")

    # Deploy validated notebooks
    for source, target in deployment_plan:

        print(f"Deploying: {source.name}")

        run_cli([
            "workspace",
            "import",
            target,
            "--file",
            str(source),
            "--format",
            "SOURCE",
            "--language",
            "PYTHON",
            "--overwrite"
        ])

        print(f"Successfully deployed: {target}")

    print(
        f"Deployment completed: "
        f"{len(deployment_plan)} notebooks."
    )


if __name__ == "__main__":
    deploy_notebooks()
