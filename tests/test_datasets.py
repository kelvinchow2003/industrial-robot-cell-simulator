"""Phase 6b: random training scenes, expert episodes and LeRobot datasets."""
import json
import math

import mujoco
import numpy as np
import pyarrow.parquet as pq
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import datasets as D
from cellsim.sim import scenes, vision
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError

SMALL = dict(fps=5, size=(128, 96))


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))


# --------------------------------------------------------------------------- scenes
def test_scenes_are_random_but_reproducible():
    a, b = scenes.build("pick_colour", 7), scenes.build("pick_colour", 7)
    assert a.cell.to_dict() == b.cell.to_dict() and a.task == b.task
    seen = {json.dumps(scenes.build("pick_colour", k).cell.to_dict(), sort_keys=True) for k in range(6)}
    assert len(seen) == 6
    for k in range(6):
        sc = scenes.build("pick_colour", k)
        t = sc.task
        assert 3 <= len(t["parts"]) <= 5 and t["part"] in t["parts"]
        colour = t["instruction"].split()[2]
        named = [p for p in t["parts"] if vision.colour_name(sc.cell.get(p)) == colour]
        assert named == [t["part"]], (t["instruction"], [vision.colour_name(sc.cell.get(p)) for p in t["parts"]])
        rob = sc.cell.get(t["robot"])
        assert rob.params["gripper"]["mode"] == "contact" and rob.params["wrist_camera"]
        assert len(sc.cell.programs[t["robot"]]["steps"]) == 6
        assert sc.cell.lighting and 0.5 < sc.cell.lighting["key"] < 1.5
    with pytest.raises(ValueError, match="Unknown template"):
        scenes.build("nope", 0)


def test_scene_lighting_reaches_the_model_and_the_file(tmp_path):
    sc = scenes.build("pick_place", 3)
    s = Session(sc.cell)
    m = s.engine.model
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "key")
    base = Session(Cell()).engine.model
    assert not np.allclose(m.light_diffuse[key], base.light_diffuse[key])
    f = tmp_path / "scene.cell"
    sc.cell.save(f)
    assert Cell.load(f).lighting == sc.cell.lighting


def test_random_scene_command_is_undoable():
    s = Session(Cell(name="mine"))
    s.stack.run("add_object", {"item": "table"})
    before = s.cell.to_dict()
    res = s.stack.run("random_scene", {"template": "pick_place", "seed": 4, "family": "can"})
    assert res["task"]["family"] == "can" and s.cell.name.startswith("Pick & place")
    assert s.plan(res["task"]["robot"]).level != "bad"
    s.stack.undo()
    assert s.cell.to_dict() == before
    s.stack.redo()
    assert s.cell.to_dict() == scenes.build("pick_place", 4, "can").cell.to_dict()
    with pytest.raises(CommandError, match="Unknown part family"):
        s.stack.run("random_scene", {"family": "anvils"})


@pytest.mark.parametrize("family", ["can", "box"])
def test_teacher_succeeds_in_contact_mode_anywhere_on_the_table(family):
    """Regression: an arm link brushing a table used to shake the driven arm inside each
    physics step and drag friction-held parts out of the gripper (only at some poses)."""
    ok = 0
    for seed in range(4):
        sc = scenes.build("pick_place", seed, family)
        s = Session(sc.cell)
        if s.plan(sc.task["robot"]).level == "bad":
            continue
        rep = s.run_headless()
        assert [e["event"] for e in rep["events"]] == ["grip", "release"], (seed, rep["events"])
        ok += 1
    assert ok >= 3


# --------------------------------------------------------------------------- episodes + datasets
def _seed_ok(template="pick_place", family="can", start=0):
    k = start
    while Session(scenes.build(template, k, family).cell).plan(scenes.build(template, k, family).task["robot"]).level == "bad":
        k += 1
    return k


def test_record_one_expert_episode(tmp_path):
    seed = _seed_ok()
    ep = D.record("pick_place", seed, "can", out_dir=str(tmp_path), **SMALL)
    assert ep.success and ep.outcome == "success" and ep.length > 20
    assert ep.state.shape == (ep.length, 7) and ep.action.shape == (ep.length, 7)
    # the action is where the teacher puts the arm next, plus its gripper command
    assert np.allclose(ep.action[:-1, :6], ep.state[1:, :6])
    g = ep.state[:, 6]
    assert g[0] < 0.05 and g.max() > 0.15 and g[-1] < 0.05          # open → closed on the 66 mm can → open again
    assert set(np.unique(ep.action[:, 6])) == {0.0, 1.0}
    assert set(ep.videos) == {"top", "wrist"}
    for c, f in ep.videos.items():
        import av
        with av.open(f) as v:
            frames = [x for x in v.decode(video=0)]
        assert len(frames) == ep.length and (frames[0].width, frames[0].height) == (128, 96)
    assert 0 < ep.peak_load_pct < 100


def test_generate_writes_a_lerobot_dataset_and_adds_to_it():
    res = D.generate("cans", episodes=2, template="pick_place", family="can", **SMALL)
    assert res["episodes"] == 2 and res["total_episodes"] == 2
    ds = D.path_of("cans")
    info = json.loads((ds / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["fps"] == 5 and info["total_episodes"] == 2
    f = info["features"]
    assert f["observation.state"]["shape"] == [7] and f["observation.images.top"]["shape"] == [96, 128, 3]
    assert f["observation.images.wrist"]["info"]["video.codec"] in ("av1", "h264")
    eps = [json.loads(x) for x in (ds / "meta" / "episodes.jsonl").read_text().splitlines()]
    tasks = [json.loads(x) for x in (ds / "meta" / "tasks.jsonl").read_text().splitlines()]
    assert [e["episode_index"] for e in eps] == [0, 1] and all(e["success"] for e in eps)
    assert {t["task"] for t in tasks} == {e["tasks"][0] for e in eps}
    n0 = eps[0]["length"]
    t1 = pq.read_table(ds / info["data_path"].format(episode_chunk=0, episode_index=1))
    assert t1.column("index").to_pylist()[0] == n0 and t1.column("episode_index").to_pylist() == [1] * t1.num_rows
    assert t1.column("next.done").to_pylist()[-1] is True and t1.column("next.reward").to_pylist()[-1] == 1.0
    for cam in ("top", "wrist"):
        assert (ds / info["video_path"].format(episode_chunk=0, video_key=f"observation.images.{cam}",
                                               episode_index=1)).exists()
    st = [json.loads(x) for x in (ds / "meta" / "episodes_stats.jsonl").read_text().splitlines()]
    assert len(st[0]["stats"]["observation.images.top"]["mean"]) == 3 and st[1]["stats"]["index"]["min"] == [n0]
    # more episodes into the same dataset: new seeds, indices carry on
    D.generate("cans", episodes=1, template="pick_place", family="can", **SMALL)
    s = D.summary("cans")
    assert s["episodes"] == 3 and s["success_rate"] == 1.0
    _, eps = D.load("cans")
    assert len({e["seed"] for e in eps}) == 3
    with pytest.raises(ValueError, match="records at 5 fps"):
        D.generate("cans", episodes=1, fps=10, size=(128, 96))


def test_failures_are_kept_or_dropped(monkeypatch):
    real = D.record

    def flaky(**kw):
        ep = real(**kw)
        if kw["seed"] % 2:
            ep.outcome, ep.why = "dropped", "Can slipped out of the gripper"
        return ep
    monkeypatch.setattr(D, "record", flaky)
    seen = []
    D.generate("mixed", episodes=3, family="can", progress=lambda p: seen.append(p.to_dict()), **SMALL)
    _, eps = D.load("mixed")
    assert [e["outcome"] for e in eps].count("dropped") >= 1 and seen[-1]["outcomes"]["dropped"] >= 1
    t = pq.read_table(D._data_file(D.path_of("mixed"), next(e["episode_index"] for e in eps if not e["success"])))
    assert t.column("next.reward").to_pylist()[-1] == 0.0
    D.generate("clean", episodes=2, family="can", keep_failures=False, **SMALL)
    _, eps = D.load("clean")
    assert len(eps) == 2 and all(e["success"] for e in eps)


def test_delete_episode_moves_the_rest_up():
    D.generate("three", episodes=3, family="can", **SMALL)
    _, before = D.load("three")
    D.delete_episode("three", 0)
    info, eps = D.load("three")
    assert info["total_episodes"] == 2 and [e["seed"] for e in eps] == [e["seed"] for e in before[1:]]
    ds = D.path_of("three")
    t = pq.read_table(D._data_file(ds, 0))
    assert t.column("index").to_pylist()[0] == 0 and set(t.column("episode_index").to_pylist()) == {0}
    assert not D._data_file(ds, 2).exists() and len(D.episode_frames("three", 1, "wrist")) == eps[1]["length"]


def test_worker_processes_record_in_seed_order():
    res = D.generate("par", episodes=2, family="box", workers=2, **SMALL)
    assert res["episodes"] == 2
    _, eps = D.load("par")
    assert [e["seed"] for e in eps] == sorted(e["seed"] for e in eps)


def test_claude_records_and_inspects_datasets_over_the_api():
    b = HeadlessBackend()
    tpl = b.call("list_scene_templates", {})
    assert {t["template"] for t in tpl["templates"]} == set(scenes.TEMPLATES)
    res = b.call("execute", {"command": "random_scene", "args": {"template": "pick_colour", "seed": 2}})
    assert res["task"]["instruction"].startswith("pick the")
    st = b.call("generate_dataset", {"name": "api set", "episodes": 1, "family": "can", "fps": 5, "width": 128,
                                     "height": 96, "workers": 0, "wait": True})
    assert st["status"] == "done" and st["episodes"] == 1
    assert b.call("dataset_job", {})["status"] == "done"
    assert [d["name"] for d in b.call("list_datasets", {})["datasets"]] == ["api set"]
    ds = b.call("get_dataset", {"name": "api set"})
    assert ds["episodes"] == 1 and ds["episode_list"][0]["outcome"] == "success"
    ep = b.call("get_episode", {"name": "api set", "episode": 0, "camera": "wrist", "frames": 3})
    assert ep["png_base64"] and len(ep["frames_shown"]) == 3 and len(ep["grip_command_frames"]) == 1
    with pytest.raises(Exception, match="Name a dataset"):
        b.call("generate_dataset", {"name": "../evil", "episodes": 1})
    b.call("delete_episode", {"name": "api set", "episode": 0})
    assert b.call("get_dataset", {"name": "api set"})["episodes"] == 0
