import base64
import json

import pytest

from cellsim.api.backends import AppBackend, HeadlessBackend
from cellsim.api.dispatch import ApiError, Dispatcher
from cellsim.api.server import ApiServer
from cellsim.session import Session


@pytest.fixture
def isolated_discovery(tmp_path, monkeypatch):
    """Never touch the real %APPDATA%/CellSim/api.json from tests."""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    return tmp_path / "CellSim" / "api.json"


def test_headless_backend_builds_simulates_renders():
    b = HeadlessBackend()
    b.call("execute", {"command": "add_object", "args": {"kind": "table"}})
    rid = b.call("execute", {"command": "add_object", "args": {"kind": "robot", "pos": [-0.8, 0, 0]}})["id"]
    b.call("execute", {"command": "add_object", "args": {"kind": "box", "pos": [0, 0, 1.0]}})
    b.call("sim", {"action": "step", "seconds": 1.5})
    state = b.call("get_state", {})
    box = next(o for o in state["objects"] if o["kind"] == "box")
    assert box["sim_pos_mm"][2] == pytest.approx(750, abs=5)
    png = base64.b64decode(b.call("render_view", {"width": 320, "height": 200})["png_base64"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert b.call("undo", {})["undone"] == "Add box"
    assert rid in {o["id"] for o in b.call("get_cell", {})["objects"]}
    b.close()


def test_dispatcher_rejects_unknown_and_bad_input():
    d = Dispatcher(Session(), lambda w, h, c: b"", "test")
    with pytest.raises(ApiError):
        d.handle("format_disk", {})
    with pytest.raises(ApiError):
        d.handle("execute", {"command": "add_object", "args": {"kind": "spaceship"}})
    with pytest.raises(ApiError):
        d.handle("sim", {"action": "step", "seconds": 10_000})


def test_websocket_roundtrip_and_token(isolated_discovery):
    session = Session()
    d = Dispatcher(session, lambda w, h, c: b"png", "test-app")
    srv = ApiServer(d.handle, port=0)
    srv.start()
    try:
        info = json.loads(isolated_discovery.read_text())
        assert info["url"].startswith("ws://127.0.0.1:")
        app = AppBackend.discover()
        assert app is not None and app.call("ping", {})["frontend"] == "test-app"
        app.call("execute", {"command": "add_object", "args": {"kind": "box"}})
        assert len(session.cell.objects) == 1                 # change landed in the app's session
        with pytest.raises(ApiError):
            app.call("execute", {"command": "nope"})
        bad = AppBackend(info["url"], "wrong-token")
        with pytest.raises(Exception):
            bad.call("ping", {})
    finally:
        srv.stop()
    assert not isolated_discovery.exists()                    # cleaned up on stop


def test_discover_returns_none_without_app(isolated_discovery):
    assert AppBackend.discover() is None
    isolated_discovery.parent.mkdir(parents=True)
    isolated_discovery.write_text(json.dumps({"url": "ws://127.0.0.1:1", "token": "x", "pid": 1}))
    assert AppBackend.discover() is None                      # stale file is ignored
