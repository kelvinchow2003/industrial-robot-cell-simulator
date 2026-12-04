"""
Program mode in the 3D view (PLAN §2.3 / §2.4).

* **Grab the tool and drag.** The blue handle sits on the robot's TCP. The tool
  slides on a horizontal plane (Shift: vertical) and keeps its orientation; a
  ghost robot previews the pose, coloured green / amber / red with a one-line
  reason, and the reach circle shows where the arm can go. It snaps onto part
  tops (Alt: no snapping). Let go and the robot moves there (one undo step).
* **Waypoints** are numbered markers on the robot's path. Click one to select
  its card; drag it to move the waypoint (it re-ties itself to whatever it now
  sits on, so the program follows that object).
* **Pick & place in 3 clicks**: click a part, click where it should go — or drag
  the part onto the spot. Six cards appear, tied to the part and the target.
* Space adds a waypoint at the tool, R turns the tool (or the selected
  waypoint) 90°, Delete removes the selected step, Esc cancels.

Everything ends up as ordinary commands, so it is undoable and identical to
what Claude does over MCP.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..sim import parts, planner, snapping
from ..sim import program as P
from ..sim.commands import CommandError
from ..sim.library import ROBOTS

HANDLE_PX = 22         # how close (screen px) a press must be to grab the tool
MARKER_PX = 14
SNAP_M = 0.04          # snap the tool onto a part's grasp point within this distance
LEVEL_RGB = {"ok": (0.12, 0.44, 0.92), "warn": (0.85, 0.55, 0.10), "bad": (0.84, 0.27, 0.27)}
GHOST_RGB = {"ok": (0.16, 0.72, 0.42), "warn": (0.90, 0.60, 0.12), "bad": (0.88, 0.26, 0.26)}
LEVEL_QT = {"ok": "#1f6feb", "warn": "#c7811a", "bad": "#d64545"}
STEP_QT = {"move": "#1f6feb", "pick": "#1a9e5f", "place": "#d64545", "wait": "#7b8794", "palletize": "#d68a12", "ai_pick": "#6d4fd6"}


class ProgramState(QObject):
    """Which robot is being programmed and which step is selected — shared by the
    3D view, the program strip, the Inspector and the program panel."""
    changed = Signal()

    def __init__(self, session):
        super().__init__()
        self.session = session
        self._robot: str | None = None
        self.step: str | None = None

    @property
    def robot(self) -> str | None:
        cell = self.session.cell
        if self._robot in cell.objects and cell.objects[self._robot].kind == "robot":
            return self._robot
        robots = cell.robots()
        return robots[0].id if robots else None

    def set_robot(self, rid: str | None) -> None:
        if rid != self._robot:
            self._robot = rid
            self.step = None
            self.changed.emit()

    def set_step(self, sid: str | None) -> None:
        if sid is not None:
            try:
                rid, _, _ = P.find_step(self.session.cell, sid)
                self._robot = rid
            except KeyError:
                sid = None
        if sid != self.step:
            self.step = sid
            self.changed.emit()

    def validate(self) -> None:
        """Drop a selection that no longer exists (after undo / delete)."""
        if self.step is not None:
            try:
                P.find_step(self.session.cell, self.step)
            except KeyError:
                self.step = None
                self.changed.emit()

    def steps(self) -> list[dict]:
        rid = self.robot
        return list((P.program_of(self.session.cell, rid) or {}).get("steps", [])) if rid else []

    def insert_index(self) -> int:
        """New steps go after the selected one (or at the end)."""
        steps = self.steps()
        for i, s in enumerate(steps):
            if s["id"] == self.step:
                return i + 1
        return len(steps)


def object_under(cell, pos, exclude=frozenset(), above: float = 0.6):
    """The part / support whose top is directly below ``pos`` (within ``above`` m)."""
    best = None
    for o in cell.objects.values():
        if o.id in exclude or o.kind not in snapping.SUPPORT_KINDS:
            continue
        top = snapping.top_z(o)
        if -0.01 <= pos[2] - top <= above and snapping.contains(o, pos):
            if best is None or top > snapping.top_z(best):
                best = o
    return best


class BadgeLayer(QWidget):
    """Transparent layer over the GL view for crisp numbered badges and labels."""

    def __init__(self, vp, view: "ProgramView"):
        super().__init__(vp)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        try:
            self.view.paint(p)
        finally:
            p.end()


class ProgramView:
    def __init__(self, vp, state: ProgramState):
        self.vp = vp
        self.state = state
        self.session = vp.session
        self.active = False
        self.drag: dict | None = None
        self.ghost: dict | None = None          # {rid, q, level, reason}
        self.flow: dict | None = None           # 3-click pick & place in progress
        self.cursor: tuple[float, float] | None = None
        self._plan = None
        self._plan_key = None
        self._path_cache: tuple | None = None
        self.badges = BadgeLayer(vp, self)
        self.badges.hide()

    # ------------------------------------------------------------------ helpers
    @property
    def cell(self):
        return self.session.cell

    def set_active(self, on: bool) -> None:
        self.active = on
        self.vp.setMouseTracking(on)
        self.badges.setVisible(on)
        self.badges.setGeometry(self.vp.rect())
        if not on:
            self.cancel()

    def cancel(self) -> None:
        self.drag = self.ghost = self.flow = None
        self.vp.update()

    def plan(self):
        """The active robot's plan; kept stale while dragging so the drag stays smooth."""
        rid = self.state.robot
        if rid is None:
            return None
        key = (rid, self.session.revision)
        if self._plan_key != key and self.drag is None:
            try:
                self._plan = self.session.plan(rid)
            except Exception:  # noqa: BLE001 - never let a bad step break drawing
                self._plan = None
            self._plan_key = key
        return self._plan if self._plan is not None and self._plan.robot == rid else None

    def tcp(self, rid: str) -> np.ndarray:
        p, R = self.session.engine.tcp_pose(rid)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def markers(self) -> list[dict]:
        out = []
        plan = self.plan()
        plans = {sp.id: sp for sp in plan.steps} if plan else {}
        for n, s in enumerate(self.state.steps(), 1):
            if s["type"] == "wait":
                continue
            try:
                pos = P.step_world(self.cell, s)[:3, 3]
            except KeyError:
                continue
            sp = plans.get(s["id"])
            out.append({"id": s["id"], "n": n, "pos": pos, "type": s["type"],
                        "level": sp.level if sp else "ok", "reason": sp.reason if sp else ""})
        return out

    def _screen(self, p):
        return self.vp.world_to_widget(p)

    def _near(self, x, y, p, px) -> bool:
        s = self._screen(p)
        return s is not None and math.hypot(s[0] - x, s[1] - y) <= px

    def _plane_hit(self, x, y, z0, vertical_through=None):
        o, d = self.vp._ray(x, y)
        if vertical_through is not None:
            gl = self.vp.scn.camera[0]
            n = np.array([gl.forward[0], gl.forward[1], 0.0])
            if np.linalg.norm(n) < 1e-6:
                return None
            n /= np.linalg.norm(n)
            den = d @ n
            if abs(den) < 1e-6:
                return None
            t = ((np.asarray(vertical_through) - o) @ n) / den
        else:
            if abs(d[2]) < 1e-6:
                return None
            t = (z0 - o[2]) / d[2]
        return o + t * d if t > 0 else None

    def _snap(self, pos, free: bool, exclude=frozenset()) -> tuple[np.ndarray, str]:
        if free:
            return pos, ""
        best, best_d = None, SNAP_M
        for o in self.cell.objects.values():
            if not parts.is_part(o) or o.id in exclude:
                continue
            g = (P.object_frame(o) @ np.append(parts.grasp_local(o), 1.0))[:3]      # where the cup holds it
            d = float(np.linalg.norm(g - pos))
            if d < best_d:
                best, best_d = (g, o), d
        if best is not None:
            return best[0], f"on top of {best[1].name}"
        out = pos.copy()
        out[:2] = np.round(pos[:2] / snapping.GRID) * snapping.GRID
        return out, ""

    def _status(self, text: str) -> None:
        self.vp.status.emit(text)

    # ------------------------------------------------------------------ 3D overlays (MuJoCo geoms)
    def add_overlays(self) -> None:
        vp, rid = self.vp, self.state.robot
        if rid is None or rid not in self.session.engine.info.robot_tcp:
            return
        # robot path
        plan = self.plan()
        if plan is not None and len(plan.q) > 1:
            if self._path_cache is None or self._path_cache[0] is not plan:
                kin = planner.kinematics(self.cell, rid)
                every = max(3, len(plan.q) // 1500)          # a whole pallet is thousands of samples
                self._path_cache = (plan, plan.tcp_path(kin, every=every))
            pts = self._path_cache[1]
            for a, b in zip(pts[:-1], pts[1:]):
                vp._line(a, b, [0.12, 0.44, 0.92, 0.55], 2.0)
        # palletize cards: the planned stack as ghost boxes (amber / red where a box has a problem)
        if plan is not None:
            for sp in plan.steps:
                if sp.type != "palletize" or not sp.boxes:
                    continue
                try:
                    st = P.find_step(self.cell, sp.id)[2]
                    src = self.cell.get(st["source"])
                    size = src.params["feed"]["params"]["size"]
                except (KeyError, TypeError):
                    continue
                sel = sp.id == self.state.step
                for b in sp.boxes:
                    T = b.T_part
                    rgba = {"ok": [0.80, 0.63, 0.43, 0.30 if sel else 0.16], "warn": [0.95, 0.66, 0.15, 0.45],
                            "bad": [0.88, 0.25, 0.25, 0.5]}[b.level]
                    c = T[:3, 3] + T[:3, 2] * size[2] / 2
                    vp._geom(mujoco.mjtGeom.mjGEOM_BOX, [size[0] / 2 - 0.002, size[1] / 2 - 0.002, size[2] / 2 - 0.002],
                             c, rgba, T[:3, :3])
        # waypoint markers
        for m in self.markers():
            sel = m["id"] == self.state.step
            r = 0.024 if sel else 0.016
            vp._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], m["pos"], [*LEVEL_RGB[m["level"]], 0.95 if sel else 0.8])
        # the tool handle
        T = self.tcp(rid)
        if not (self.drag and self.drag["kind"] == "tool"):
            vp._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.032, 0, 0], T[:3, 3], [0.12, 0.44, 0.92, 0.30])
            vp._geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.07, 0.002, 0], T[:3, 3], [0.12, 0.44, 0.92, 0.22])
        # dragging: ghost + reach circle at the tool's height + the target point
        if self.ghost is not None:
            g = self.ghost
            vp.add_robot_ghost(g["rid"], g["q"], [*GHOST_RGB[g["level"]], 0.38])
            self._reach_circle(g["rid"], g["pos"][2])
            vp._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.014, 0, 0], g["pos"], [*GHOST_RGB[g["level"]], 1.0])
        # pick & place: highlight the part, preview where it lands
        fl = self.flow
        if fl and fl.get("part") in self.cell.objects:
            part = self.cell.get(fl["part"])
            vp._footprint(part.kind, part.params, [*part.pose.pos[:2], snapping.top_z(part)], part.pose.rpy[2],
                          [0.16, 0.72, 0.42, 1.0])
            tgt = fl.get("preview")
            if tgt is not None:
                sx, sy, sz = part.params["size"]
                pos = tgt["pos"]
                vp._geom(mujoco.mjtGeom.mjGEOM_BOX, [sx / 2, sy / 2, sz / 2], [pos[0], pos[1], pos[2] + sz / 2],
                         [0.16, 0.72, 0.42, 0.30], P.rpy_matrix([0, 0, tgt["yaw"]]))
                vp._footprint("box", part.params, pos, tgt["yaw"], [0.16, 0.72, 0.42, 1.0])
                a = np.array([*part.pose.pos[:2], snapping.top_z(part) + 0.02])
                vp._line(a, [pos[0], pos[1], pos[2] + sz + 0.02], [0.16, 0.72, 0.42, 0.9], 3.0)

    def _reach_circle(self, rid: str, z: float) -> None:
        obj = self.cell.get(rid)
        reach = ROBOTS[obj.params["model"]].reach_m
        kin = planner.kinematics(self.cell, rid)
        sh = kin.fk_frames(np.zeros(kin.dof))[2][:3, 3]
        dz = z + planner.tool_length(obj.params) - sh[2]          # flange is above the tool tip
        if abs(dz) >= reach:
            return
        r = math.sqrt(reach * reach - dz * dz)
        pts = [np.array([sh[0] + r * math.cos(a), sh[1] + r * math.sin(a), z])
               for a in np.linspace(0, 2 * math.pi, 73)]
        for a, b in zip(pts[:-1], pts[1:]):
            self.vp._line(a, b, [0.12, 0.44, 0.92, 0.45], 1.5)

    # ------------------------------------------------------------------ 2D overlay (badges, labels)
    def paint(self, p: QPainter) -> None:
        if not self.active or self.vp.scn is None:
            return
        f = QFont("Segoe UI", 8)
        f.setBold(True)
        p.setFont(f)
        for m in self.markers():
            s = self._screen(m["pos"])
            if s is None:
                continue
            sel = m["id"] == self.state.step
            c = QPointF(s[0] + 13, s[1] - 13)
            r = 10 if sel else 8.5
            p.setPen(QPen(QColor("white"), 1.6))
            p.setBrush(QColor(LEVEL_QT[m["level"]] if m["level"] != "ok" else STEP_QT[m["type"]]))
            p.drawEllipse(c, r, r)
            p.setPen(QColor("white"))
            p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(m["n"]))
        g = self.ghost
        if g is not None and self.cursor is not None:
            icon = {"ok": "✓", "warn": "⚠", "bad": "✕"}[g["level"]]
            text = f"{icon}  {g['reason'] or 'Reachable'}"
            if g.get("snap"):
                text += f"  ·  {g['snap']}"
            self._pill(p, self.cursor[0] + 16, self.cursor[1] + 18, text, LEVEL_QT[g["level"]])
        elif self.flow is not None and self.cursor is not None:
            self._pill(p, self.cursor[0] + 16, self.cursor[1] + 18, self.flow["prompt"], "#1a9e5f")

    def _pill(self, p: QPainter, x: float, y: float, text: str, color: str) -> None:
        f = QFont("Segoe UI", 9)
        f.setBold(True)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 20
        x = max(8.0, min(x, self.vp.width() - w - 8))          # keep it on screen
        y = max(8.0, min(y, self.vp.height() - 34))
        rect = QRectF(x, y, w, 26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 240))
        p.drawRoundedRect(rect, 8, 8)
        p.setPen(QPen(QColor(color), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect, 8, 8)
        p.setPen(QColor(color))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    # ------------------------------------------------------------------ mouse
    def press(self, ev) -> bool:
        if ev.button() != Qt.MouseButton.LeftButton:
            return False
        x, y = ev.position().x(), ev.position().y()
        self.cursor = (x, y)
        rid = self.state.robot
        mods = ev.modifiers()
        if self.flow is not None and self.flow["stage"] == "target":
            self.drag = {"kind": "flow_click", "at": (x, y)}
            return True
        if rid is not None and rid in self.session.engine.info.robot_tcp:
            T = self.tcp(rid)
            if self._near(x, y, T[:3, 3], HANDLE_PX):
                self._begin_drag("tool", rid, T, x, y, mods)
                return True
        for m in reversed(self.markers()):
            if self._near(x, y, m["pos"], MARKER_PX):
                self.state.set_step(m["id"])
                step = P.find_step(self.cell, m["id"])[2]
                T = P.step_world(self.cell, step)
                self._begin_drag("marker", self.state.robot, T, x, y, mods, step=m["id"])
                return True
        oid, _ = self.vp._pick(x, y)
        obj = self.cell.objects.get(oid or "")
        if parts.is_part(obj):
            if self.flow is not None and self.flow["stage"] == "part" or self.flow is None:
                kind = self.flow["kind"] if self.flow else "pickplace"
                index = self.flow.get("index") if self.flow else None
                self._choose_part(obj.id, kind, index)
                self.drag = {"kind": "part", "at": (x, y), "moved": False}
                return True
        if obj is not None and obj.kind == "robot":
            self.state.set_robot(obj.id)
            return False                     # still orbit on drag
        if self.flow is not None and self.flow["stage"] == "part":
            self._status("That isn't a part — click a carton or box (Esc to cancel)")
            return True
        self.state.set_step(None)
        return False

    def _begin_drag(self, kind, rid, T, x, y, mods, step=None) -> None:
        z0 = float(T[2, 3])
        hit = self._plane_hit(x, y, z0)
        self.drag = {"kind": kind, "rid": rid, "T0": T.copy(), "step": step, "at": (x, y), "moved": False,
                     "offset": (T[:3, 3] - hit) if hit is not None else np.zeros(3), "z0": z0,
                     "q": planner.start_q(self.cell, rid) if kind == "tool" else None}
        if kind == "marker":
            plan = self.plan()
            sp = plan.step(step) if plan else None
            self.drag["q"] = sp.q if sp is not None and sp.q is not None else planner.start_q(self.cell, rid)

    def move(self, ev) -> bool:
        x, y = ev.position().x(), ev.position().y()
        self.cursor = (x, y)
        dr = self.drag
        if dr is None:
            if self.flow is not None and self.flow["stage"] == "target":
                self._preview_target(x, y)
            self.badges.update()
            return False
        if dr["kind"] in ("flow_click",):
            return True
        if dr["kind"] == "part":
            if math.hypot(x - dr["at"][0], y - dr["at"][1]) > 4:
                dr["moved"] = True
            self._preview_target(x, y)
            return True
        if not dr["moved"] and math.hypot(x - dr["at"][0], y - dr["at"][1]) < 4:
            return True
        dr["moved"] = True
        shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        free = bool(ev.modifiers() & Qt.KeyboardModifier.AltModifier)
        T0 = dr["T0"]
        if shift:
            hit = self._plane_hit(x, y, None, vertical_through=dr.get("last", T0[:3, 3]))
            if hit is None:
                return True
            pos = np.array([dr.get("last", T0[:3, 3])[0], dr.get("last", T0[:3, 3])[1], hit[2]])
            if not free:
                pos[2] = round(pos[2] / snapping.GRID) * snapping.GRID
            snap = ""
        else:
            z = dr.get("last", T0[:3, 3])[2]
            hit = self._plane_hit(x, y, z)
            if hit is None:
                return True
            pos = hit + np.array([dr["offset"][0], dr["offset"][1], 0.0])
            pos[2] = z
            pos, snap = self._snap(pos, free)
        dr["last"] = pos.copy()
        T = T0.copy()
        T[:3, 3] = pos
        r = planner.reach_check(self.cell, dr["rid"], T, prefer=dr["q"], quick=True)
        if r.q is not None:
            dr["q"] = r.q
        self.ghost = {"rid": dr["rid"], "q": dr["q"], "level": r.level, "reason": r.reason if r.level != "ok" else "",
                      "pos": pos, "snap": snap, "T": T}
        self._status(f"x {pos[0]*1000:.0f}  y {pos[1]*1000:.0f}  z {pos[2]*1000:.0f} mm  ·  "
                     f"{r.reason}  ·  Shift = up/down  ·  Alt = no snapping")
        self.vp.update()
        self.badges.update()
        return True

    def release(self, ev) -> bool:
        dr, self.drag = self.drag, None
        if dr is None:
            return False
        x, y = ev.position().x(), ev.position().y()
        run = self.session.stack.run
        try:
            if dr["kind"] == "part":
                if dr["moved"] and self.flow and self.flow.get("preview"):
                    self._finish_flow()
                return True
            if dr["kind"] == "flow_click":
                self._preview_target(x, y)
                if self.flow and self.flow.get("preview"):
                    self._finish_flow()
                return True
            g, self.ghost = self.ghost, None
            if not dr["moved"] or g is None:
                return True
            if g["level"] == "bad":
                self._status(f"Can't go there — {g['reason']}. Nothing changed.")
                return True
            if dr["kind"] == "tool":
                run("set_robot_pose", {"robot": dr["rid"], "q": [float(v) for v in g["q"]]})
                self._status("Moved the tool  ·  Space adds a waypoint here  ·  Ctrl+Z to undo")
            else:
                under = object_under(self.cell, g["pos"])
                run("update_step", {"step": dr["step"], "ref": under.id if under else "cell",
                                    "world_pos": [float(v) for v in g["pos"]]})
                self._status("Moved the waypoint" + (f" — tied to {under.name}" if under else "") +
                             "  ·  Ctrl+Z to undo")
        except CommandError as e:
            self._status(str(e))
        finally:
            self.vp.update()
            self.badges.update()
        return True

    # ------------------------------------------------------------------ pick & place flow
    def start_flow(self, kind: str = "pickplace", index: int | None = None) -> None:
        """kind: pickplace (click part, then target) | pick (click part) | place (click target)."""
        if self.state.robot is None:
            self._status("Add a robot first (Build mode)")
            return
        if kind == "place":
            part = self._carried_part(index)
            if part is None:
                self._status("Add a Pick before a Place, so the robot has something to put down")
                return
            self.flow = {"kind": kind, "stage": "target", "part": part, "index": index,
                         "prompt": f"Click where {self.cell.get(part).name} should go"}
        else:
            self.flow = {"kind": kind, "stage": "part", "index": index, "prompt": "Click the part to pick"}
        self._status(self.flow["prompt"] + "  ·  Esc to cancel")
        self.vp.setFocus()
        self.vp.update()
        self.badges.update()

    def _carried_part(self, index: int | None) -> str | None:
        steps = self.state.steps()
        upto = len(steps) if index is None else index
        for s in reversed(steps[:upto]):
            if s["type"] == "pick" and s.get("ref") in self.cell.objects:
                return s["ref"]
        return None

    def _choose_part(self, part: str, kind: str, index) -> None:
        if kind == "pick":
            self.flow = None
            self._generate({"part": part, "half": "pick"}, index)
            return
        name = self.cell.get(part).name
        self.flow = {"kind": kind, "stage": "target", "part": part, "index": index,
                     "prompt": f"Now click where {name} should go"}
        self._status(f"Picking {name} — now click where it should go (a pallet, table, part or the floor)"
                     "  ·  or drag it there  ·  Esc to cancel")
        self.vp.update()

    def _preview_target(self, x, y) -> None:
        fl = self.flow
        if fl is None or fl.get("part") not in self.cell.objects:
            return
        part = self.cell.get(fl["part"])
        excl = {part.id, *snapping.riders(self.cell, part.id)}
        o, d = self.vp._ray(x, y)
        hit = snapping.ray_hit_surface(self.cell, o, d, excl)
        if hit is None:
            fl["preview"] = None
            return
        snap = snapping.snap_xy(self.cell, hit[0][:2], "box", part.params, excl, hint=hit[1])
        sup = self.cell.objects.get(snap.support or "")
        yaw = float(sup.pose.rpy[2]) if sup is not None else 0.0
        fl["preview"] = {"pos": snap.pos, "support": snap.support, "yaw": yaw}
        fl["prompt"] = f"Place {part.name} {snap.label}"
        self.vp.update()
        self.badges.update()

    def _finish_flow(self) -> None:
        fl, self.flow = self.flow, None
        pv = fl["preview"]
        args = {"part": fl["part"], "target": pv["support"], "pos": [pv["pos"][0], pv["pos"][1], 0.0]}
        if fl["kind"] == "place":
            args["half"] = "place"
        self._generate(args, fl.get("index"))

    def _generate(self, args: dict, index) -> None:
        args = dict(args, robot=self.state.robot)
        if index is not None:
            args["index"] = index
        try:
            res = self.session.stack.run("generate_pick_place", args)
        except CommandError as e:
            self._status(str(e))
            return
        self.state.set_step(res["steps"][-1 if args.get("half") != "pick" else 1])
        plan = self.plan()
        bad = [sp for sp in (plan.steps if plan else []) if sp.id in res["steps"] and sp.level != "ok"]
        what = {"pick": "approach, pick, lift", "place": "approach, place, retract"}.get(
            args.get("half"), "approach, pick, lift, travel, place, retract")
        msg = f"Added {len(res['steps'])} steps: {what}"
        if bad:
            msg += f"  ·  ⚠ {bad[0].reason}"
        else:
            msg += "  ·  press ▶ Play to watch it  ·  Ctrl+Z to undo"
        self._status(msg)
        self.vp.update()

    # ------------------------------------------------------------------ keys
    def add_waypoint(self, index: int | None = None) -> None:
        """A Move step where the tool is now, tied to whatever the tool is over."""
        rid = self.state.robot
        if rid is None:
            return
        T = self.tcp(rid)
        under = object_under(self.cell, T[:3, 3])
        try:
            res = self.session.stack.run("add_waypoint", {
                "robot": rid, "ref": under.id if under else None,
                "index": self.state.insert_index() if index is None else index})
        except CommandError as e:
            self._status(str(e))
            return
        self.state.set_step(res["step"])
        self._status("Added a waypoint" + (f" tied to {under.name}" if under else "") +
                     "  ·  drag the tool and press Space for the next one")

    def key(self, ev) -> bool:
        k = ev.key()
        if k == Qt.Key.Key_Escape and (self.flow or self.drag):
            self.cancel()
            self._status("Cancelled")
            return True
        if k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.state.step:
            sid = self.state.step
            self.state.set_step(None)
            try:
                self.session.stack.run("remove_step", {"step": sid})
            except CommandError as e:
                self._status(str(e))
            return True
        if k == Qt.Key.Key_R:
            self.rotate(-90 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 90)
            return True
        return False

    def rotate(self, deg: float) -> None:
        """Turn the selected waypoint (or the tool) about its axis."""
        run = self.session.stack.run
        try:
            if self.state.step:
                _, _, st = P.find_step(self.cell, self.state.step)
                if P.has_pose(st):
                    r = list(st["rpy"])
                    r[2] = math.remainder(r[2] + math.radians(deg), 2 * math.pi)
                    run("update_step", {"step": st["id"], "rpy": r})
                    self._status(f"Turned the waypoint {deg:+.0f}°")
                return
            rid = self.state.robot
            if rid is None:
                return
            T = self.tcp(rid)
            c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            T[:3, :3] = Rz @ T[:3, :3]
            r = planner.reach_check(self.cell, rid, T)
            if not r.ok:
                self._status(f"Can't turn the tool — {r.reason}")
                return
            run("set_robot_pose", {"robot": rid, "q": [float(v) for v in r.q]})
            self._status(f"Turned the tool {deg:+.0f}°")
        except CommandError as e:
            self._status(str(e))
        self.vp.update()

    def tick(self) -> None:
        if self.active:
            self.badges.update()
