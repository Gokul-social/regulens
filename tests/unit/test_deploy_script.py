import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy_cloud_run.sh"


def test_deploy_script_exists_and_is_valid_bash():
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_deploy_script_refuses_to_run_without_project_id():
    env = {"PATH": "/usr/bin:/bin"}
    result = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "PROJECT_ID" in result.stderr


def test_deploy_script_mentions_the_spec_required_resource_settings():
    contents = SCRIPT.read_text()
    assert "--memory 2Gi" in contents
    assert "--cpu 2" in contents
    assert "--concurrency" in contents
    assert "--set-secrets" in contents
    assert "linux/amd64" in contents
