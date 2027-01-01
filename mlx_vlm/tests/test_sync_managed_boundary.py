"""Fork-only P6/P7 managed-boundary checks; standalone distributed/mesh is excluded.

Use fresh CPU-only processes and mocked generation/HTTP transport. Audit before
app imports, normal lifespan and chat; permit only existing router monitoring
outputs. S1's complete argv golden already pins worker loopback binding.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

FORK = Path(__file__).resolve().parents[2]

BOOTSTRAP = r"""
import json, os, pathlib, sys, tempfile
sys.path.insert(0, sys.argv[1])
tempfile.gettempdir()  # Resolve Python's temporary-directory probe before auditing.
root = pathlib.Path.cwd()
kind = sys.argv[2]
# The manager takes one lock file per JSONL log (mlx-serve `jsonl.py`), so that managers sharing a log directory
# cannot lose a record; the lock files are empty and live beside the logs.
allowed_files = {root / 'monitoring' / name for name in ('mlx-serve.log', 'events.jsonl', 'requests.jsonl', 'memory.jsonl',
    '.events.jsonl.lock', '.requests.jsonl.lock', '.memory.jsonl.lock')} if kind == 'router' else set()
allowed_files.add(pathlib.Path(os.devnull))  # Discarded logging is not persistent state.
allowed_dirs = {root / 'monitoring'} if kind == 'router' else set()
activity = []
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
        activity.append({'event': event})
        raise AssertionError('managed startup/chat attempted peer/network/process activity: ' + event)
    path = None
    if event == 'open' and not isinstance(args[0], int):
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            path = pathlib.Path(args[0]).resolve()
            allowed = allowed_files
    elif event == 'os.mkdir':
        path = pathlib.Path(args[0]).resolve()
        allowed = allowed_dirs
    if path is not None and path not in allowed:
        activity.append({'event': event, 'path': str(path)})
        raise AssertionError('unexpected managed startup/chat state write: ' + str(path))
sys.addaudithook(audit)
"""

ROUTER = r"""
import httpx
from fastapi.testclient import TestClient
from mlx_serve import config, process_manager, router
from mlx_serve.main import app
from starlette.routing import Match
management_prefixes = ('/cluster', '/internal', '/mesh', '/v1/cluster', '/v1/internal', '/v1/mesh', '/v1/meshes', '/v1/sessions')
probes = (
 ('GET', '/v1/cluster'), ('POST', '/v1/cluster'), ('GET', '/v1/cluster/status'),
 ('GET', '/internal/distributed/identity'), ('POST', '/internal/distributed/session'),
 ('DELETE', '/internal/distributed/session/example'),
 ('GET', '/v1/meshes'), ('POST', '/v1/meshes'), ('GET', '/v1/meshes/example'),
 ('POST', '/v1/meshes/example/generate'),
 ('GET', '/v1/sessions'), ('POST', '/v1/sessions'), ('DELETE', '/v1/sessions/example'),
)
for route in app.routes:
    path = getattr(route, 'path', '')
    assert not any(path == prefix or path.startswith(prefix + '/') for prefix in management_prefixes), ('management route registered', path)
    for method, target in probes:
        for scope_type in ('http', 'websocket'):
            scope = dict(type=scope_type, path=target, root_path='', method=method, headers=[], query_string=b'', scheme='http', server=('test', 80), client=('test', 1), subprotocols=[])
            match, _ = route.matches(scope)
            assert match == Match.NONE, ('route/mount/catch-all reaches management namespace', path, target, scope_type)
seen = []
async def ensure_model(name):
    assert name == 'Qwen3.8-27B-mlx-uniform-4bit'
    return False
process_manager.ensure_model = ensure_model

def transport(request):
    assert str(request.url) == f'http://127.0.0.1:{config.MLX_PORT}/v1/chat/completions'
    body = json.loads(request.content)
    assert body['model'] == 'caslca/Qwen3.8-27B-mlx-uniform-4bit'
    seen.append(body['stream'])
    if body['stream']:
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', headers={'content-type':'text/event-stream'})
    return httpx.Response(200, json={'choices':[{'message':{'content':'ok'}}], 'usage':{'completion_tokens':1}})
router._HTTP_CLIENT = httpx.AsyncClient(transport=httpx.MockTransport(transport))
with TestClient(app) as client:
    for method, target in probes:
        response = client.request(method, target, json={})
        assert response.status_code == 404, (method, response.url, response.status_code)
    for stream in (False, True):
        response = client.post('/v1/chat/completions', json={'model':'Qwen3.8-27B-mlx-uniform-4bit', 'messages':[{'role':'user','content':'Hi'}], 'stream':stream})
        assert response.status_code == 200 and 'ok' in response.text, response.text
assert seen == [False, True]
assert not activity, activity
print('SYNC_BOUNDARY_JSON=' + json.dumps({'kind':kind, 'management_probes':len(probes), 'chat_streams':seen, 'activity':activity}))
"""

WORKER = r"""
import pytest
code = pytest.main(['-q', '-s', '-p', 'no:cacheprovider', str(pathlib.Path(sys.argv[1]) / 'mlx_vlm/tests/test_sync_normal_chat_contract.py')])
assert code == 0, code
assert not activity, activity
print('SYNC_BOUNDARY_JSON=' + json.dumps({'kind':kind, 'normal_chat_cases':6, 'activity':activity}))
"""


def run_isolated(tmp_path, interpreter, source, kind, script):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("MLX_", "MLX_VLM_", "APC_", "OPENCODE_")):
            env.pop(key)
    env.pop("CLAUDE_CODE_CHILD_NOTES_DIR", None)
    env.pop("PYTHONPATH", None)
    for key in (
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "TMPDIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
    ):
        folder = tmp_path / key.lower()
        folder.mkdir()
        env[key] = str(folder)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if kind == "router":
        registry = tmp_path / "models.yaml"
        (tmp_path / "monitoring").mkdir()
        registry.write_text(
            "mlx_port: 18091\nmanager_port: 18095\nmonitoring:\n  log_dir: "
            + str(tmp_path / "monitoring")
            + "\nmodels:\n  - name: Qwen3.8-27B-mlx-uniform-4bit\n    type: vision\n    hf_path: caslca/Qwen3.8-27B-mlx-uniform-4bit\n"
        )
        env["MLX_SERVE_CONFIG"] = str(registry)
    proc = subprocess.run(
        [str(interpreter), "-I", "-B", "-c", BOOTSTRAP + script, str(source), kind],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "SYNC_BOUNDARY_JSON=" in proc.stdout, proc.stdout


@pytest.mark.requires_mlx_serve
def test_managed_outer_router_has_only_supported_routes_and_monitoring_outputs(
    tmp_path,
):
    sibling = FORK.parent / "mlx-serve"
    interpreter = sibling / ".venv/bin/python"
    if not interpreter.exists():
        pytest.skip("runnable sibling mlx-serve environment required")
    run_isolated(tmp_path, interpreter, sibling / "src", "router", ROUTER)


def test_managed_worker_startup_and_ordinary_chat_create_no_peer_or_mesh_state(
    tmp_path,
):
    run_isolated(tmp_path, sys.executable, FORK, "worker", WORKER)
