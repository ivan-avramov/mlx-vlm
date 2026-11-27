"""Run the preserved APC contracts in an isolated NumPy child per case group.

Pytest sees each behavioral case individually. Child-only modules have no
pytest discovery names. Collection here reads only the case manifest.
"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SUPPORT = HERE / "apc_oracle"
CASES = json.loads((SUPPORT / "case_ids.json").read_text())


@pytest.fixture(scope="session")
def child_cases(tmp_path_factory):
    results = {}

    def run(group):
        if group in results:
            return results[group]
        work = tmp_path_factory.mktemp(f"worker-{group}")
        xml = work / "cases.xml"
        source = Path(os.environ.get("SABLE_WORKER_SOURCE", HERE.parent)).resolve()
        env = dict(
            os.environ,
            SABLE_WORKER_SOURCE=str(source),
            TMPDIR=str(work),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH"):
            env.pop(key, None)
        args = [
            sys.executable,
            "-B",
            str(SUPPORT / "numpy_runner.py"),
            group,
            "-q",
            "--tb=line",
            "--show-capture=no",
            "-s",
            f"--basetemp={work / 'tmp'}",
            f"--junitxml={xml}",
        ]
        with (
            (work / "stdout").open("w") as stdout,
            (work / "stderr").open("w") as stderr,
        ):
            process = subprocess.run(
                args,
                cwd=source,
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=90,
                check=False,
            )
        assert (
            process.returncode in (0, 1) and xml.is_file()
        ), f"Child execution failed, see {work}"
        rows = list(ET.parse(xml).iter("testcase"))
        lookup = {row.get("name"): row for row in rows}
        assert len(lookup) == len(rows) and set(lookup) == set(
            CASES[group]
        ), f"Case manifest drift, see {work}"
        results[group] = lookup, work
        return results[group]

    return run


@pytest.mark.parametrize(
    "group,name",
    [
        pytest.param(group, name, id=f"{group}-{name}")
        for group, names in CASES.items()
        for name in names
    ],
)
def test_worker_apc_contract(group, name, child_cases):
    rows, work = child_cases(group)
    problem = next(
        (child for child in rows[name] if child.tag in ("failure", "error", "skipped")),
        None,
    )
    if problem is not None:
        pytest.fail(
            f"{problem.tag}: {problem.get('message')} (child receipts in {work})",
            pytrace=False,
        )
