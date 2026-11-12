"""Phase 6a: cameras, what they see (set-of-marks), the AI pick planners and the AI pick card."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import ai_pick, cameras, planner, vision
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError

RED, BLUE = [0.85, 0.15, 0.15, 1.0], [0.2, 0.4, 0.85, 1.0]


def _cell():
    """UR10e + 2F-85; three cans (silver, red, blue) on a table; an empty second table; an overhead camera."""
    s = Session(Cell(name="ai"))
    r = s.stack.run
    ped = r("add_object", {"item": "pedestal"})["id"]
    rob = r("add_object", {"item": "ur10e", "on": ped})["id"]
    r("mount_gripper", {"gripper": "robotiq_2f85"})
    t1 = r("add_object", {"item": "table", "pos": [0.75, 0, 0]})["id"]
    cans = [r("add_object", {"item": "can", "on": t1, "pos": [x, y, 0], **({"params": {"color": c}} if c else {})})["id"]
            for x, y, c in [(0.6, 0.2, None), (0.85, -0.2, RED), (0.95, 0.2, BLUE)]]
    t2 = r("add_object", {"item": "table", "pos": [0, 0.95, 0], "rpy": [0, 0, math.pi / 2]})["id"]
    cam = r("add_object", {"item": "overhead_camera", "pos": [0.5, 0.3, 0], "params": {"mount_height": 2.4}})["id"]
    return s, dict(rob=rob, t1=t1, t2=t2, cam=cam, silver=cans[0], red=cans[1], blue=cans[2])


# --------------------------------------------------------------------------- cameras
def test_cameras_are_placed_aimed_and_named():
    s, ids = _cell()
    cam = s.cell.get(ids["cam"])
    assert cam.pose.pos[2] == pytest.approx(2.4) and cam.name == "Camera"
    R = cameras.rotation(s.cell, cam)
    assert R[:, 2] @ [0, 0, 1] == pytest.approx(1.0)                     # overhead: looks straight down (-z)
    side = s.stack.run("add_object", {"item": "side_camera", "pos": [2.0, -1.5, 0]})["id"]
    so = s.cell.get(side)
    look = -cameras.rotation(s.cell, so)[:, 2]
    to_centre = cameras.scene_centre(s.cell) - np.array(so.pose.pos)
    assert look @ (to_centre / np.linalg.norm(to_centre)) == pytest.approx(1.0, abs=1e-6)
    s.stack.run("set_params", {"id": ids["rob"], "params": {"wrist_camera": True}})
    assert set(cameras.names(s.cell)) == {f"{ids['cam']}/cam", f"{side}/cam", f"{ids['rob']}/wrist_cam"}
    assert cameras.resolve(s.cell, ids["rob"]) == f"{ids['rob']}/wrist_cam"
    assert cameras.resolve(s.cell, None) == f"{ids['cam']}/cam"
    with pytest.raises(ValueError, match="No camera 'nope'"):
        cameras.resolve(s.cell, "nope")
    # a camera is looks only: never an obstacle for planned moves
    assert all(o.kind != "camera" for o, *_ in planner._solids(s.cell))


def test_marks_follow_what_the_camera_sees():
    s, ids = _cell()
    mk = vision.marked(s.engine, ids["cam"])
    assert set(mk.parts.values()) == {ids["silver"], ids["red"], ids["blue"]}
    assert {ids["t1"], ids["t2"]} <= set(mk.places.values())
    leg = {row["id"]: row for row in mk.legend(s.engine)}
    assert leg[ids["red"]]["colour"] == "red" and leg[ids["blue"]]["colour"] == "blue"
    # depth: the pixel under a can's mark is the top of that can
    fr = mk.frame
    u, v = mk.at[mk.mark_of(ids["red"])]
    p = fr.deproject(u, v)
    assert p[2] == pytest.approx(0.75 + 0.115, abs=0.01)
    assert np.linalg.norm(p[:2] - [0.85, -0.2]) < 0.04
    # a wrist camera at the robot's pose sees from there
    s.stack.run("set_params", {"id": ids["rob"], "params": {"wrist_camera": True}})
    s.stack.run("jog_tool", {"robot": ids["rob"], "pos": [0.75, 0.0, 1.35]})
    assert len(vision.marked(s.engine, ids["rob"]).parts) >= 2


# --------------------------------------------------------------------------- offline planner
@pytest.mark.parametrize("text,part,target", [
    ("pick the red can and put it on table 2", "red", "t2"),
    ("put the blue can onto the other table", "blue", "t2"),
    ("move the left can to the table", "silver", "t2"),       # leftmost in the image; not back where it is
    ("the nearest can on table 2", "silver", "t2"),
])
def test_offline_planner_reads_the_instruction(text, part, target):
    s, ids = _cell()
    d = ai_pick.ask(s.engine, text, ids["cam"], "offline", ids["rob"])
    assert (d["part"], d["target"]) == (ids[part], ids[target]), d["reason"]
    assert d["planner"] == "offline" and d["reason"]


def test_offline_planner_explains_what_it_cant_do():
    s, ids = _cell()
    with pytest.raises(ai_pick.AIError, match="I can't see .*green bottle.* sees: 1: "):
        ai_pick.ask(s.engine, "pick the green bottle onto table 2", ids["cam"], "offline")
    with pytest.raises(ai_pick.AIError, match="Where should it go"):
        ai_pick.ask(s.engine, "pick the red can", ids["cam"], "offline")
    with pytest.raises(ai_pick.AIError, match="Say what to pick"):
        ai_pick.ask(s.engine, "  ", ids["cam"], "offline")


def test_the_ai_knows_what_the_gripper_can_hold():
    s, ids = _cell()
    big = s.stack.run("add_object", {"item": "bottle", "on": ids["t1"], "pos": [0.65, -0.2, 0],
                                     "params": {"color": [0.2, 0.65, 0.3, 1]}})["id"]   # 90 mm: 2F-85 opens 85
    assert big in ai_pick.cant_hold(s.engine, ids["rob"], [big, ids["red"]])
    with pytest.raises(ai_pick.AIError, match="can't hold Bottle .*85"):
        ai_pick.ask(s.engine, "the green bottle onto table 2", ids["cam"], "offline", ids["rob"])
    with pytest.raises(ai_pick.AIError, match="can't hold Bottle"):
        ai_pick.manual(s.engine, "x", big, ids["t2"])
    # Claude is told, and a choice of it anyway is refused
    mk = vision.marked(s.engine, ids["cam"])
    fake = _FakeClaude({"part_mark": int(mk.mark_of(big)), "target_mark": mk.mark_of(ids["t2"]), "reason": "r"})
    with pytest.raises(ai_pick.AIError, match="can't hold it"):
        ai_pick.ask(s.engine, "the bottle", ids["cam"], "claude", ids["rob"], client=fake)
    assert f"can't hold: {mk.mark_of(big)} (" in fake.calls[0]["messages"][0]["content"][1]["text"]


# --------------------------------------------------------------------------- Claude planner (fake client)
class _FakeClaude:
    def __init__(self, answer=None, stop="end_turn", error=None):
        self.calls, self._answer, self._stop, self._error = [], answer, stop, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self._error is not None:
            raise self._error
        return SimpleNamespace(stop_reason=self._stop,
                               content=[SimpleNamespace(type="text", text=json.dumps(self._answer))])


def test_claude_planner_sends_the_marked_image_and_reads_the_answer():
    s, ids = _cell()
    mk = vision.marked(s.engine, ids["cam"])
    fake = _FakeClaude({"part_mark": int(mk.mark_of(ids["blue"])), "target_mark": mk.mark_of(ids["t2"]),
                        "reason": "The blue can is the only blue thing; table 2 is empty."})
    d = ai_pick.ask(s.engine, "the blue one onto the empty table", ids["cam"], "auto", ids["rob"], client=fake)
    assert (d["part"], d["target"], d["planner"]) == (ids["blue"], ids["t2"], "claude")
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    content = kw["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"
    assert "the blue one onto the empty table" in content[1]["text"]
    # answers that don't match the image are refused, refusals and API errors become plain reasons
    with pytest.raises(ai_pick.AIError, match="mark 42"):
        ai_pick.ask(s.engine, "x", ids["cam"], "claude", client=_FakeClaude({"part_mark": 42, "target_mark": "B",
                                                                              "reason": ""}))
    with pytest.raises(ai_pick.AIError, match="declined"):
        ai_pick.ask(s.engine, "x", ids["cam"], "claude", client=_FakeClaude({}, stop="refusal"))
    import anthropic
    import httpx2 as httpx
    err = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    with pytest.raises(ai_pick.AIError, match="Can't reach Claude"):
        ai_pick.ask(s.engine, "x", ids["cam"], "claude", client=_FakeClaude(error=err))


# --------------------------------------------------------------------------- the card
def test_ai_pick_cards_plan_run_and_share_a_table():
    s, ids = _cell()
    for text in ("pick the red can and put it on table 2", "now the blue can onto table 2",
                 "and the silver can on table 2"):
        d = ai_pick.ask(s.engine, text, ids["cam"], "offline", ids["rob"])
        s.stack.run("ai_pick", {"instruction": text, "decision": d})
    steps = s.cell.programs[ids["rob"]]["steps"]
    assert [st["type"] for st in steps] == ["ai_pick"] * 3
    spots = [st["decision"].get("place_xy") for st in steps]
    assert spots[0] is None and spots[1] and spots[2] and spots[1] != spots[2]      # each its own spot
    plan = s.plan(ids["rob"])
    assert plan.level == "ok", [(sp.level, sp.reason) for sp in plan.steps]
    rep = s.run_headless()
    assert [e["event"] for e in rep["events"]] == ["grip", "release"] * 3 and rep["knocked_parts"] == []
    t2 = s.cell.get(ids["t2"])
    for k in ("red", "blue", "silver"):
        p = next(x for x in rep["parts"] if x["id"] == ids[k])["pos_mm"]
        assert p[2] == pytest.approx(750, abs=3) and abs(p[1] - 950) < 400 and abs(p[0]) < 600, (k, p, t2.pose.pos)
    # the card can't be edited like a waypoint; removing its part makes it ask again
    with pytest.raises(CommandError, match="no waypoint"):
        s.stack.run("update_step", {"step": steps[0]["id"], "pos": [0, 0, 0]})
    s.stack.run("remove_object", {"id": ids["red"]})
    sp = s.plan(ids["rob"]).steps[0]
    assert sp.level == "bad" and "press Ask again" in sp.reason
    s.stack.undo()
    assert s.plan(ids["rob"]).level == "ok"


def test_claude_drives_ai_picks_over_the_api():
    b = HeadlessBackend()
    ex = lambda c, a: b.call("execute", {"command": c, "args": a})      # noqa: E731
    ped = ex("add_object", {"item": "pedestal"})["id"]
    rob = ex("add_object", {"item": "ur10e", "on": ped})["id"]
    ex("mount_gripper", {"gripper": "robotiq_2f85"})
    t1 = ex("add_object", {"item": "table", "pos": [0.75, 0, 0]})["id"]
    red = ex("add_object", {"item": "can", "on": t1, "params": {"color": RED}})["id"]
    blue = ex("add_object", {"item": "can", "on": t1, "pos": [0.75, 0.25, 0], "params": {"color": BLUE}})["id"]
    t2 = ex("add_object", {"item": "table", "pos": [0, 0.95, 0], "rpy": [0, 0, math.pi / 2]})["id"]
    ex("add_object", {"item": "overhead_camera", "pos": [0.5, 0.3, 0]})
    ex("set_params", {"id": rob, "params": {"wrist_camera": True}})
    cams = b.call("list_cameras", {})
    assert len(cams["cameras"]) == 2 and "claude_vision_ready" in cams
    img = b.call("get_camera_image", {})
    assert img["png_base64"] and {m["id"] for m in img["marks"]} >= {red, t1, t2}
    res = b.call("ai_pick", {"instruction": "red can onto table 2", "planner": "offline"})
    assert res["decision"]["part"] == red and res["decision"]["target"] == t2 and res["status"] == "ok"
    # Claude as its own planner: it looked at the image and names the part and the place
    res2 = b.call("ai_pick", {"instruction": "the blue one too", "part": blue, "target": t2, "reason": "test"})
    assert res2["decision"]["planner"] == "mcp"
    prog = b.call("get_program", {})["programs"][0]["steps"]
    assert [p["type"] for p in prog] == ["ai_pick", "ai_pick"] and prog[0]["decided"] and prog[1]["planner"] == "mcp"
    rep = b.call("run_program", {})
    assert [e["event"] for e in rep["events"]] == ["grip", "release", "grip", "release"]
    b.close()
