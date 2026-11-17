"""Phase 6c: closed-loop rollouts, training data, the training worker, models in AI pick."""
import json
import math

import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import ai_pick, models, rollout, scenes, vision
from cellsim.sim import datasets as D
from cellsim.train import data

SMALL = dict(fps=10, size=(160, 120))


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))


def _seed(template="pick_colour", family="can", start=0):
    k = start
    while True:
        sc = scenes.build(template, k, family)
        if Session(sc.cell).plan(sc.task["robot"]).level != "bad":
            return k
        k += 1


# --------------------------------------------------------------------------- labels + rollouts
def test_episodes_know_where_the_part_is_in_the_picture(tmp_path):
    seed = _seed()
    ep = D.record("pick_colour", seed, "can", out_dir=str(tmp_path), cameras=("top",), size=(320, 240))
    lab = ep.labels["top"]
    assert lab["pick_visible"] and set(lab["parts"]) <= set(ep.task["parts"])
    assert lab["parts"][ep.task["part"]] == lab["pick"]
    sc = scenes.build("pick_colour", seed, "can")                 # the same scene: the label is on that part
    s = Session(sc.cell)
    fr = vision.capture(s.engine, sc.task["camera"], 320, 240)
    near = [round(lab["pick"][1] * 240) + dy for dy in range(0, 12)]
    hits = {fr.ids[fr.objects[y, round(lab["pick"][0] * 320)]] for y in near if fr.objects[y, round(lab["pick"][0] * 320)] >= 0}
    assert sc.task["part"] in hits


def test_the_teacher_replayed_in_closed_loop_succeeds(tmp_path):
    ok = 0
    for family in ("can", "box"):
        seed = _seed("pick_place", family)
        ep = D.record("pick_place", seed, family, out_dir=str(tmp_path), cameras=())
        o = rollout.run_policy("pick_place", seed, rollout.replay_policy(ep.action), family, cameras=("top",),
                               size=(64, 48))
        assert o.outcome == "success", (family, o.to_dict())
        ok += 1
    assert ok == 2


def test_a_policy_that_does_nothing_times_out():
    seed = _seed()
    still = lambda obs: np.repeat(np.r_[obs.state[:6], 0.0][None], 20, 0)       # noqa: E731
    o = rollout.run_policy("pick_colour", seed, still, "can", cameras=("top",), size=(64, 48), max_seconds=2.0)
    assert o.outcome == "timeout" and not o.success


def test_pick_point_rollouts_judge_the_right_and_the_wrong_part(tmp_path):
    seed = _seed()
    ep = D.record("pick_colour", seed, "can", out_dir=str(tmp_path), cameras=("top",), size=(320, 240))
    lab = ep.labels["top"]
    right = rollout.run_pickpoint("pick_colour", seed, lambda rgb, text: lab["pick"], "can")
    assert right.outcome == "success" and right.chose == ep.task["part"]
    other = next(uv for p, uv in lab["parts"].items() if p != ep.task["part"])
    wrong = rollout.run_pickpoint("pick_colour", seed, lambda rgb, text: other, "can")
    assert wrong.outcome == "wrong_part"
    nothing = rollout.run_pickpoint("pick_colour", seed, lambda rgb, text: (0.02, 0.02), "can")
    assert nothing.outcome == "missed" and nothing.chose is None
    s = rollout.summarize([right, wrong, nothing])
    assert s["success_rate"] == pytest.approx(1 / 3, abs=1e-3) and s["outcomes"]["wrong_part"] == 1


# --------------------------------------------------------------------------- training data (no PyTorch)
def test_training_samples_come_from_the_dataset():
    D.generate("cans", episodes=3, template="pick_colour", family="can", **SMALL)
    eps, S, A, E = data.episodes_table("cans")
    assert len(S) == len(A) == len(E) == sum(e["length"] for e in eps)
    imgs = data.frames("cans", "top", (80, 60))
    assert imgs.shape == (len(S), 60, 80, 3) and imgs[5].mean() > 20
    again = data.frames("cans", "top", (80, 60))                   # cached
    assert np.array_equal(np.asarray(again[7]), np.asarray(imgs[7]))
    tr, va = data.split(eps, 0.34)
    assert len(va) == 1 and not tr & va
    pp = data.PickPointSamples.build("cans", eps, A, E)
    assert len(pp) > 10 and np.all((pp.uv > 0) & (pp.uv < 1))
    for i in range(len(pp)):                                      # only frames before the gripper closes
        assert A[pp.frame[i], 6] < 0.5 or pp.frame[i] == 0
    pol = data.PolicySamples.build(eps, tr)
    assert len(pol) == sum(e["length"] for e in eps if e["episode_index"] in tr)
    assert set(data.vocabulary(eps)) >= {"<unk>", "pick", "can", "table"}


# --------------------------------------------------------------------------- models in AI pick
def test_ai_pick_can_use_a_trained_model(monkeypatch):
    sc = scenes.build("pick_colour", _seed())
    s = Session(sc.cell)
    t = sc.task
    fr = vision.capture(s.engine, t["camera"], 800, 600)
    px = fr.pixels_of(t["part"])
    u, v = px[:, 0].mean() / 800, px[:, 1].mean() / 600

    class FakeModel:
        def point(self, rgb, text):
            assert rgb.shape[2] == 3 and text == t["instruction"]
            return u, v
    monkeypatch.setattr(models, "predictor", lambda name: FakeModel())
    monkeypatch.setattr(models, "model_info", lambda name: {"name": name, "kind": "pickpoint"})
    d = ai_pick.ask(s.engine, t["instruction"], t["camera"], "model:cans-pp", t["robot"])
    assert d["part"] == t["part"] and d["target"] == t["target"]
    assert d["planner"] == "model" and d["model"] == "cans-pp" and d["reason"].startswith("Pointed at")
    monkeypatch.setattr(models, "predictor", lambda name: type("M", (), {"point": lambda self, r, x: (0.01, 0.01)})())
    with pytest.raises(ai_pick.AIError, match="pointed at nothing"):
        ai_pick.ask(s.engine, t["instruction"], t["camera"], "model:cans-pp", t["robot"])
    monkeypatch.setattr(models, "model_info", lambda name: {"name": name, "kind": "act"})
    with pytest.raises(ai_pick.AIError, match="drives the arm itself"):
        ai_pick.ask(s.engine, t["instruction"], t["camera"], "model:cans-act", t["robot"])
    with pytest.raises(ai_pick.AIError, match="model:<name>"):
        ai_pick.ask(s.engine, t["instruction"], t["camera"], "telepathy", t["robot"])


def test_models_api_without_models():
    b = HeadlessBackend()
    res = b.call("list_models", {})
    assert res["models"] == [] and "training_ready" in res
    assert b.call("model_job", {})["status"] in ("idle", "done", "failed", "stopped")
    with pytest.raises(Exception, match="No trained model"):
        b.call("evaluate_model", {"name": "ghost"})


# --------------------------------------------------------------------------- the real worker (needs .venv-train)
needs_torch = pytest.mark.skipif(not models.available()[0], reason="training environment not installed")


@needs_torch
def test_the_pick_point_peak_works_at_the_image_edges():
    """A peak in a corner or on an edge: the 3×3 refinement window is clipped (it once crashed there)."""
    import subprocess
    code = ("import torch, json\n"
            "from cellsim.train.models import PickPointNet\n"
            "out = []\n"
            "for y, x in [(0, 0), (14, 19), (0, 19), (14, 0), (7, 9)]:\n"
            "    l = torch.full((1, 15, 20), -10.0); l[0, y, x] = 10.0\n"
            "    out.append(PickPointNet.peak(l)[0].tolist())\n"
            "print(json.dumps(out))\n")
    r = subprocess.run([models.available()[1], "-c", code], cwd=models.ROOT, env=models._env(),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    uv = np.array(json.loads(r.stdout.strip().splitlines()[-1]))
    want = np.array([[0.5 / 20, 0.5 / 15], [19.5 / 20, 14.5 / 15], [19.5 / 20, 0.5 / 15],
                     [0.5 / 20, 14.5 / 15], [9.5 / 20, 7.5 / 15]])
    assert np.allclose(uv, want, atol=1e-3)


@needs_torch
def test_train_evaluate_and_serve_a_pick_point_model():
    D.generate("cans", episodes=4, template="pick_colour", family="can", fps=10, size=(320, 240))
    j = models.start_training("cans", "cans-pp", "pickpoint", steps=40, batch=8)
    with pytest.raises(ValueError, match="Already training"):         # one GPU job at a time
        models.start_training("cans", "other", "pickpoint", steps=40)
    j.wait(600)
    st = j.status()
    assert st["status"] == "done", st
    card = models.model_info("cans-pp")
    assert card["kind"] == "pickpoint" and card["steps"] == 40 and card["val_px_error"] is not None
    assert len(j.history) >= 2
    e = models.start_evaluation("cans-pp", scenes=2)
    e.wait(600)
    st = e.status()
    assert st["status"] == "done" and st["result"]["scenes"] == 2, st
    assert len(models.evaluation_detail("cans-pp")) == 2
    assert "evaluation" in models.model_info("cans-pp")
    p = models.predictor("cans-pp")
    u, v = p.point(np.zeros((240, 320, 3), np.uint8), "pick the red can")
    assert 0 <= u <= 1 and 0 <= v <= 1
    p.close()
    models._PRED.clear()
    models.delete_model("cans-pp")
    assert models.list_models() == []


@needs_torch
def test_an_act_policy_trains_and_drives_the_robot():
    D.generate("cans", episodes=2, template="pick_colour", family="can", **SMALL)
    j = models.start_training("cans", "cans-act", "act", steps=20, batch=4)
    j.wait(600)
    assert j.status()["status"] == "done", j.status()
    e = models.start_evaluation("cans-act", scenes=1, videos=1)
    e.wait(600)
    st = e.status()
    assert st["status"] == "done" and st["result"]["scenes"] == 1, st
    assert math.isfinite(models.model_info("cans-act")["final_loss"])
    json.dumps(st)
