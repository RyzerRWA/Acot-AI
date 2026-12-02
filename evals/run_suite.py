"""Stream ACOT test conversations once, then grade and trace the same requests."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen
from statistics import median, quantiles
from uuid import uuid4


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TOOLS = REPO.parent / "outputs" / "acot-eval-tools"
WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stop_service(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # A Windows virtualenv launcher can own a second interpreter process.
        import psutil

        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(children, timeout=5)
        for child in alive:
            child.kill()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def service(command, env, workdir, log_path, health_url, expected=None):
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=WINDOW_FLAGS)
        try:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError(f"Service stopped during startup. See {log_path}")
                try:
                    with urlopen(health_url, timeout=2) as response:
                        if response.status == 200 and (expected is None or json.load(response) == expected):
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"Service did not become ready. See {log_path}")
            yield
        finally:
            stop_service(process)


def promptfoo_results(report, env):
    package_dir = TOOLS / "node_modules" / "promptfoo"
    cli = read_json(package_dir / "package.json")["bin"]
    cli = cli["promptfoo"] if isinstance(cli, dict) else cli
    command = [
        shutil.which("node") or "node", str(package_dir / cli), "eval",
        "-c", str(HERE / "promptfooconfig.cjs"), "--no-cache", "--no-progress-bar", "--no-table", "-j", "1",
        "-o", str(report / "promptfoo.json"),
    ]
    result = subprocess.run(command, cwd=HERE, env=env, timeout=600, check=False)
    rows = read_json(report / "promptfoo.json")["results"]["results"]
    transcripts = {}
    checks = []
    for row in rows:
        output = (row.get("response") or {}).get("output")
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except ValueError:
                output = None
        if isinstance(output, dict) and "scenarioId" in output:
            transcripts[output["scenarioId"]] = output
        checks.append({
            "scenario": row["vars"]["scenario"],
            "passed": bool(row.get("success")),
            "reason": (row.get("gradingResult") or {}).get("reason") or row.get("error"),
        })
    return result.returncode, checks, transcripts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=18080)
    parser.add_argument("--phoenix-port", type=int, default=16006)
    default_python = REPO / "AIVenv" / "Scripts" / "python.exe" if os.name == "nt" else REPO / ".venv/bin/python"
    parser.add_argument("--app-python", type=Path, default=default_python)
    args = parser.parse_args()
    if args.api_port == args.phoenix_port:
        parser.error("The ACOT QA API and Phoenix require different ports.")
    for port in (args.api_port, args.phoenix_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

    report = REPO.parent / "outputs" / f"acot-evals-{uuid4().hex[:8]}"
    report.mkdir(parents=True)
    (report / "phoenix").mkdir()
    project = report.name
    phoenix = f"http://127.0.0.1:{args.phoenix_port}"
    api = f"http://127.0.0.1:{args.api_port}"
    env = os.environ.copy()
    env.update(
        ACOT_EVAL_PROJECT=project,
        ACOT_EVAL_PORT=str(args.api_port),
        ACOT_EVAL_PHOENIX_PORT=str(args.phoenix_port),
        ACOT_EVAL_OTEL_PACKAGES=sysconfig.get_path("purelib"),
        ACOT_PERSIST_SESSIONS="0",
        DEEPEVAL_TELEMETRY_OPT_OUT="1",
        DEEPEVAL_DISABLE_DOTENV="1",
        PROMPTFOO_DISABLE_TELEMETRY="1",
        PROMPTFOO_DISABLE_UPDATE="1",
        PROMPTFOO_DISABLE_SHARING="1",
        PROMPTFOO_CONFIG_DIR=str(report / "promptfoo"),
        HF_HUB_OFFLINE="1",
        PHOENIX_HOST="127.0.0.1",
        PHOENIX_PORT=str(args.phoenix_port),
        PHOENIX_WORKING_DIR=str(report / "phoenix"),
        PHOENIX_SQL_DATABASE_URL="sqlite:///" + (report / "phoenix" / "traces.db").as_posix(),
        PHOENIX_ALLOW_EXTERNAL_RESOURCES="false",
    )
    print(f"ACOT evaluation output: {report}", flush=True)
    phoenix_cli = Path(sys.executable).with_name("phoenix.exe" if os.name == "nt" else "phoenix")
    api_command = [str(args.app_python.resolve()), "-m", "uvicorn", "evals.qa_app:app",
                   "--host", "127.0.0.1", "--port", str(args.api_port)]
    scenarios = read_json(HERE / "scenarios.json")
    with (
        service([str(phoenix_cli), "serve"], env, report, report / "phoenix.log", phoenix + "/"),
        service(api_command, env, REPO, report / "acot-api.log", api + "/qa-health",
                expected={"project": project, "model_enabled": False}),
    ):
        exit_code, promptfoo, transcripts = promptfoo_results(report, env)
        # Read completed spans from the collector, independently of the API's log.
        from phoenix.client import Client

        client = Client(base_url=phoenix)
        for _ in range(10):
            spans = client.spans.get_spans_dataframe(project_name=project)
            if len(spans) and (spans["name"] == "ACOT stream").sum() >= sum(
                len(output["turns"]) for output in transcripts.values()
            ):
                break
            time.sleep(1)
        spans.to_json(report / "phoenix-spans.json", orient="records", date_format="iso")

    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
    os.environ["DEEPEVAL_DISABLE_LEGACY_KEYFILE"] = "1"
    os.environ.pop("CONFIDENT_API_KEY", None)
    from deepeval_checks import grade

    deepeval = grade(scenarios, transcripts)
    turns = sum(len(output["turns"]) for output in transcripts.values())
    latencies = [turn["latencyMs"] for output in transcripts.values() for turn in output["turns"]
                 if isinstance(turn.get("latencyMs"), int)]
    trace_count = int((spans["name"] == "ACOT stream").sum()) if len(spans) else 0
    child_count = len(spans) - trace_count
    summary = {
        "promptfoo": promptfoo, "deepeval": deepeval,
        "chat_turns": turns,
        "model_tokens": sum(turn.get("tokens") or 0 for output in transcripts.values() for turn in output["turns"]),
        "latency_ms": {
            "median": median(latencies) if latencies else None,
            "p95": round(quantiles(latencies, n=100, method="inclusive")[94]) if len(latencies) > 1 else None,
        },
        "phoenix": {"requests": trace_count, "internal_spans": child_count},
    }
    write_json(report / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    passed = (not exit_code and len(promptfoo) == len(scenarios)
              and all(check["passed"] for check in promptfoo + deepeval)
              and turns == trace_count and child_count > 0)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
