import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

WORKSPACE_ROOT = "/Workspace/Intelligent_Supply_Chain"

APP_NAME = "intelligent-logistics-control"

APP_WORKSPACE = f"{WORKSPACE_ROOT}/Final_application"

AGENT_WORKSPACE = f"{WORKSPACE_ROOT}/LangGraph_Agent"


def run_cli(arguments):

    subprocess.run(
        ["databricks", *arguments],
        check=True
    )


def upload_file(source, target):

    parent = target.rsplit("/", 1)[0]

    run_cli([
        "workspace",
        "mkdirs",
        parent
    ])

    run_cli([
        "workspace",
        "import",
        target,
        "--file",
        str(source),
        "--format",
        "RAW",
        "--overwrite"
    ])

    print(f"Uploaded: {target}")


def deploy_agent_modules():

    agent_dir = ROOT / "09_langgraph_agent"

    modules = [
        "tools/ml_tools.py",
        "tools/rag_tools.py",
        "tools/sql_tools.py",
        "tools/__init__.py",
        "deployment/agent.py",
        "deployment/rag_tools.py",
        "deployment/test.py"
    ]

    for module in modules:

        source = agent_dir / module

        if not source.is_file():
            raise FileNotFoundError(source)

        target = f"{AGENT_WORKSPACE}/{module}"

        upload_file(source, target)

    print("Agent modules deployed successfully.")


def deploy_application_files():

    app_dir = ROOT / "10_application"

    files = [
        "app.py",
        "app.yaml",
        "requirements.txt",
        ".streamlit/config.toml"
    ]

    for file in files:

        source = app_dir / file

        if not source.is_file():
            raise FileNotFoundError(source)

        target = f"{APP_WORKSPACE}/{file}"

        upload_file(source, target)

    print("Application files uploaded successfully.")


def deploy_application():

    run_cli([
        "apps",
        "deploy",
        APP_NAME,
        "--source-code-path",
        APP_WORKSPACE
    ])

    print("Streamlit deployment completed.")


def main():

    print("Starting agent and application deployment")

    deploy_agent_modules()

    deploy_application_files()

    deploy_application()

    print("Agent and application deployment completed")


if __name__ == "__main__":
    main()