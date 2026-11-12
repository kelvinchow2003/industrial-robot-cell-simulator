"""
MuJoCo viewport embedded in Qt.

MuJoCo renders into its own off-screen framebuffer, which we then blit (GPU
copy) into the QOpenGLWidget's framebuffer. Rendering through a
QOpenGLWidget — rather than a native child window — lets ordinary Qt widgets
float *over* the 3D view, which the clean UI design relies on (floating
toolbars, HUD pills, tooltips).

Interaction:
  * left-drag on empty space ... orbit
  * right-drag / middle-drag ... pan
  * wheel ...................... zoom
  * left-drag on an object ..... move it; it lands on whatever is under it
                                 (pedestal, table, pallet, floor) with smart
                                 snapping + guides (Alt = free). Things standing
                                 on it come along. One drag = one undo step.
  * drop a library tile ........ place that item (same snapping, live preview
                                 with footprint, guides and a robot's reach)
  * R / Shift+R ................ rotate the selection 90 / -90 degrees
  * Ctrl+D / Delete ............ duplicate / delete the selection
  * F .......................... frame the selection (or the whole cell)

Program mode (``program_view.py``): grab the tool and drag it, drag waypoint
markers, click a part then where it goes.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QImage, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..session import Session
from ..sim import snapping
from ..sim.commands import CommandError, MoveObject
from ..sim.library import ITEMS_BY_KEY, ROBOTS
from ..sim.parts import PART_KINDS

ITEM_MIME = "application/x-cellsim-item"
DRAG_START_PX = 4
GREEN = (0.20, 0.78, 0.45)
BLUE = (0.12, 0.44, 0.92)


_LOADER_READY = False


def ensure_mujoco_gl_loader() -> None:
    """MuJoCo 4.0 only initialises its OpenGL function loader when it creates a
    context through its own backend; an MjrContext made in a foreign (Qt)
    context then fails with "ARB_framebuffer_object required" even though the
    driver supports it. Warm the loader once with a throwaway MuJoCo context.
    Must run while no Qt GL context is current (it changes the current one)."""
    global _LOADER_READY
    if _LOADER_READY:
        return
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    ctx = mujoco.GLContext(16, 16)
    ctx.make_current()
    mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100).free()
    ctx.free()
    _LOADER_READY = True


def default_format() -> QSurfaceFormat:
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    # MuJoCo needs legacy GL (display lists). Don't request a version: asking
    # for "3.3 compatibility" on Intel drivers yields a context without display
    # lists, while the unversioned default gives the full 4.6 compatibility one.
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(0)            # MuJoCo multisamples its own off-screen buffer
    fmt.setSwapInterval(1)
    return fmt


class MujocoViewport(QOpenGLWidget):
    selection_changed = Signal(object)   # object id or None
    fps_updated = Signal(float)
    status = Signal(str)                 # one-line feedback for the hint bar
    item_dropped = Signal(str)           # new object id
    cad_dropped = Signal(str, float, float)   # a CAD file from Explorer, dropped at widget x, y
    gripper_mounted = Signal(object)     # robot id a gripper tile was dropped on

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        ensure_mujoco_gl_loader()
        self.session = session
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(False)
        self.setMinimumSize(320, 240)

        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(session.engine.model, self.cam)
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 135.0, -22.0, 4.2
        self.cam.lookat[:] = [0.4, 0.0, 0.55]
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn: mujoco.MjvScene | None = None
        self.con: mujoco.MjrContext | None = None

        self.selected: str | None = None
        self.editable = True          # False in Run / Present: clicks only orbit
        self.program = None           # ProgramView, attached by the main window
        self._preview: dict | None = None   # library drop preview {kind, params, snap, key}
        self._guides: list = []
        self._press: dict | None = None
        self.setAcceptDrops(True)
        self._ghost_data: mujoco.MjData | None = None
        self._drag: dict | None = None
        self._last_mouse = QPoint()
        self._frames, self._fps_t0 = 0, time.perf_counter()
        session.on_model_changed(self._on_model_changed)

    # ------------------------------------------------------------------ GL setup
    def initializeGL(self) -> None:
        self._make_mujoco_gl()

    def _make_mujoco_gl(self) -> None:
        model = self.session.engine.model
        self.scn = mujoco.MjvScene(model, maxgeom=20000)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self._ghost_data = mujoco.MjData(model)
        # fill the new scene's camera now so picking/projection work before the next paint
        self._update_scene(self.cam)

    def _on_model_changed(self) -> None:
        if self.con is None:
            return
        self.makeCurrent()
        self.con.free()
        self._make_mujoco_gl()
        self.doneCurrent()
        if self.selected and self.selected not in self.session.cell.objects:
            self.set_selected(None)
        self.update()

    # ------------------------------------------------------------------ painting
    def _render_size(self) -> tuple[int, int]:
        dpr = self.devicePixelRatioF()
        w, h = int(self.width() * dpr), int(self.height() * dpr)
        return min(w, self.con.offWidth), min(h, self.con.offHeight)

    def _update_scene(self, cam: mujoco.MjvCamera) -> None:
        eng = self.session.engine
        self.pert.select = 0
        if self.selected and self.selected in eng.info.body_of:
            self.pert.select = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY,
                                                 eng.info.body_of[self.selected])
        mujoco.mjv_updateScene(eng.model, eng.data, self.opt, self.pert, cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        self._add_overlays()
        if self.program is not None and self.program.active:
            self.program.add_overlays()

    # ------------------------------------------------------------------ overlays
    def _geom(self, gtype, size, pos, rgba, mat=None):
        if self.scn.ngeom >= self.scn.maxgeom:
            return None
        g = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                            (np.eye(3) if mat is None else np.asarray(mat, float)).ravel(),
                            np.asarray(rgba, np.float32))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        self.scn.ngeom += 1
        return g

    def _line(self, a, b, rgba, width=3.0):
        g = self._geom(mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], rgba)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))

    def _footprint(self, kind, params, pos, yaw, rgba):
        hx, hy = snapping.half_extents(kind, params)
        c, s_ = np.cos(yaw), np.sin(yaw)
        z = pos[2] + 0.003
        corners = [np.array([pos[0] + c * x - s_ * y, pos[1] + s_ * x + c * y, z])
                   for x, y in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]]
        for i in range(4):
            self._line(corners[i], corners[(i + 1) % 4], rgba, 4.0)

    def _add_overlays(self) -> None:
        # live preview of a library drop: translucent block + footprint + reach
        pv = self._preview
        if pv and pv["kind"] == "gripper":       # ring + halo on the flange it will mount to
            if pv.get("robot"):
                eng = self.session.engine
                p, R = eng.tcp_pose(pv["robot"])
                L = eng.gripper(pv["robot"]).length
                flange = p - R[:, 2] * L
                self._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.09, 0, 0], flange, [*GREEN, 0.35])
                self._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.025, 0, 0], flange, [*GREEN, 0.9])
            pv = None
        if pv:
            kind, params, pos = pv["kind"], pv["params"], pv["snap"].pos
            rgba = [*GREEN, 0.35]
            if kind == "robot":
                entry = ROBOTS[params["model"]]
                r = snapping.ROBOT_BASE_RADIUS.get(entry.model, 0.1)
                self._geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0.09, 0], [pos[0], pos[1], pos[2] + 0.09], rgba)
                self._geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [entry.reach_m, 0.0015, 0],
                           [pos[0], pos[1], pos[2] + 0.002], [*GREEN, 0.10])
            else:
                sx, sy, sz = params["size"]
                self._geom(mujoco.mjtGeom.mjGEOM_BOX, [sx / 2, sy / 2, sz / 2],
                           [pos[0], pos[1], pos[2] + sz / 2], rgba)
            self._footprint(kind, params, pos, 0.0, [*GREEN, 1.0])
        # selection: footprint outline (+ reach ring for a robot being dragged)
        if self.selected and self.selected in self.session.cell.objects:
            o = self.session.cell.get(self.selected)
            self._footprint(o.kind, o.params, o.pose.pos, o.pose.rpy[2], [*BLUE, 1.0])
            if o.kind == "robot" and self._press and self._press.get("dragging"):
                reach = ROBOTS[o.params["model"]].reach_m
                self._geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [reach, 0.0015, 0],
                           [o.pose.pos[0], o.pose.pos[1], o.pose.pos[2] + 0.002], [*BLUE, 0.08])
        for a, b in self._guides + (pv["snap"].guides if pv else []):
            self._line(a, b, [*BLUE, 1.0], 2.0)

    def add_robot_ghost(self, rid: str, q, rgba) -> None:
        """A translucent copy of robot ``rid`` at joint pose ``q`` (the drag preview),
        drawn from a second MjData into the same scene."""
        eng = self.session.engine
        m, g = eng.model, self._ghost_data
        if rid not in eng._qadr:
            return
        g.qpos[:] = eng.data.qpos
        g.qpos[eng._qadr[rid]] = q
        mujoco.mj_kinematics(m, g)
        first = self.scn.ngeom
        mujoco.mjv_addGeoms(m, g, self.opt, self.pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, self.scn)
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, eng.info.body_of[rid])
        keep = first
        for i in range(first, self.scn.ngeom):
            geom = self.scn.geoms[i]
            if not (geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and m.geom_group[geom.objid] == 2 and
                    self._in_subtree(m, m.geom_bodyid[geom.objid], base)):
                continue
            dst = self.scn.geoms[keep]
            if keep != i:             # compact: keep only this robot's visual geoms
                dst.type, dst.dataid, dst.objtype, dst.objid = geom.type, geom.dataid, geom.objtype, geom.objid
                dst.size[:], dst.pos[:], dst.mat[:] = geom.size, geom.pos, geom.mat
                dst.segid, dst.modelrbound = geom.segid, geom.modelrbound
            dst.matid = -1            # materials would override rgba
            dst.texid = -1
            dst.transparent = 1
            dst.castshadow = 0
            dst.rgba[:] = rgba
            dst.emission = 0.3
            dst.specular = 0.0
            dst.category = mujoco.mjtCatBit.mjCAT_DECOR
            keep += 1
        self.scn.ngeom = keep

    @staticmethod
    def _in_subtree(m, body: int, root: int) -> bool:
        while body > 0:
            if body == root:
                return True
            body = m.body_parentid[body]
        return False

    def paintGL(self) -> None:
        if self.con is None:
            return
        w, h = self._render_size()
        rect = mujoco.MjrRect(0, 0, w, h)
        self._update_scene(self.cam)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        mujoco.mjr_render(rect, self.scn, self.con)
        # GPU blit MuJoCo's (multisampled) off-screen buffer into Qt's FBO.
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.con.offFBO)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.defaultFramebufferObject())
        dw, dh = int(self.width() * self.devicePixelRatioF()), int(self.height() * self.devicePixelRatioF())
        if (dw, dh) == (w, h):
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        else:  # window larger than the off-screen buffer: resolve then stretch
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.con.offFBO_r)
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.con.offFBO_r)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.defaultFramebufferObject())
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, dw, dh, GL.GL_COLOR_BUFFER_BIT, GL.GL_LINEAR)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
        # MuJoCo leaves translucent geoms' alpha in the buffer; Qt composites
        # the widget with that alpha (ghost turns red/magenta). Force opaque.
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_TRUE)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        if self._program_active():
            self.program.tick()
        self._frames += 1
        now = time.perf_counter()
        if now - self._fps_t0 >= 0.5:
            self.fps_updated.emit(self._frames / (now - self._fps_t0))
            self._frames, self._fps_t0 = 0, now

    def render_png(self, width: int, height: int, camera: dict | None = None) -> bytes:
        """Render an image for the API without disturbing the user's camera."""
        cam = mujoco.MjvCamera()
        for attr in ("type", "azimuth", "elevation", "distance"):
            setattr(cam, attr, getattr(self.cam, attr))
        cam.lookat[:] = self.cam.lookat
        for k in ("azimuth", "elevation", "distance"):
            if camera and camera.get(k) is not None:
                setattr(cam, k, float(camera[k]))
        if camera and camera.get("lookat") is not None:
            cam.lookat[:] = [float(v) for v in camera["lookat"]]
        self.makeCurrent()
        try:
            width, height = min(width, self.con.offWidth), min(height, self.con.offHeight)
            self._update_scene(cam)
            rect = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
            mujoco.mjr_render(rect, self.scn, self.con)
            rgb = np.empty((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb, None, rect, self.con)
        finally:
            self.doneCurrent()
        img = QImage(np.ascontiguousarray(np.flipud(rgb)).data, width, height, 3 * width,
                     QImage.Format.Format_RGB888).copy()
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "PNG")
        return bytes(ba.data())

    # ------------------------------------------------------------------ picking
    def _ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """World-space ray through widget pixel (x, y), using the GL camera of
        the last rendered scene."""
        gl = self.scn.camera[0]
        aspect = self.width() / max(1, self.height())
        half_w = gl.frustum_width or 0.5 * aspect * (gl.frustum_top - gl.frustum_bottom)
        nx = 2.0 * x / self.width() - 1.0
        ny = 1.0 - 2.0 * y / self.height()
        fwd, up = np.array(gl.forward), np.array(gl.up)
        right = np.cross(fwd, up)
        px = gl.frustum_center + nx * half_w
        py = gl.frustum_bottom + (ny + 1) / 2 * (gl.frustum_top - gl.frustum_bottom)
        d = fwd * gl.frustum_near + right * px + up * py
        return np.array(gl.pos), d / np.linalg.norm(d)

    def world_to_widget(self, p) -> tuple[float, float] | None:
        """Project a world point to widget pixels (inverse of _ray); None if behind the camera."""
        gl = self.scn.camera[0]
        fwd, up = np.array(gl.forward), np.array(gl.up)
        right = np.cross(fwd, up)
        v = np.asarray(p, float) - np.array(gl.pos)
        z = float(v @ fwd)
        if z <= 1e-6:
            return None
        px, py = float(v @ right) * gl.frustum_near / z, float(v @ up) * gl.frustum_near / z
        aspect = self.width() / max(1, self.height())
        half_w = gl.frustum_width or 0.5 * aspect * (gl.frustum_top - gl.frustum_bottom)
        nx = (px - gl.frustum_center) / half_w
        ny = (py - gl.frustum_bottom) / (gl.frustum_top - gl.frustum_bottom) * 2 - 1
        return (nx + 1) / 2 * self.width(), (1 - ny) / 2 * self.height()

    def _pick(self, x: float, y: float) -> tuple[str | None, np.ndarray | None]:
        eng = self.session.engine
        sel_pnt = np.zeros(3)
        geomid, flexid, skinid = np.array([-1], np.int32), np.array([-1], np.int32), np.array([-1], np.int32)
        aspect = self.width() / max(1, self.height())
        body = mujoco.mjv_select(eng.model, eng.data, self.opt, aspect,
                                 x / self.width(), 1.0 - y / self.height(),
                                 self.scn, sel_pnt, geomid, flexid, skinid)
        if body < 0:
            return None, None
        return eng.object_of_geom(int(geomid[0])), sel_pnt

    @staticmethod
    def _hit_plane(origin, direction, z) -> np.ndarray | None:
        if abs(direction[2]) < 1e-6:
            return None
        t = (z - origin[2]) / direction[2]
        return origin + t * direction if t > 0 else None

    def set_selected(self, oid: str | None) -> None:
        if oid != self.selected:
            self.selected = oid
            self.selection_changed.emit(oid)
            self.update()

    # ------------------------------------------------------------------ mouse
    def _surface_under(self, x: float, y: float, exclude: set[str]):
        o, d = self._ray(x, y)
        return snapping.ray_hit_surface(self.session.cell, o, d, exclude)

    def _program_active(self) -> bool:
        return self.program is not None and self.program.active

    def mousePressEvent(self, ev) -> None:
        self._last_mouse = ev.position().toPoint()
        self._press = None
        self.setFocus()
        if self._program_active() and self.program.press(ev):
            self.update()
            return
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        x, y = ev.position().x(), ev.position().y()
        oid, _ = self._pick(x, y)
        self.set_selected(oid)
        if oid is None or not self.editable:
            return
        cell = self.session.cell
        exclude = {oid, *snapping.riders(cell, oid)}
        hit = self._surface_under(x, y, exclude)
        if hit is None:
            return
        obj = cell.get(oid)
        self._press = {"id": oid, "exclude": exclude, "at": QPoint(int(x), int(y)), "dragging": False,
                       "offset": np.array(obj.pose.pos[:2], float) - hit[0][:2]}

    def mouseMoveEvent(self, ev) -> None:
        pos = ev.position().toPoint()
        dx, dy = pos.x() - self._last_mouse.x(), pos.y() - self._last_mouse.y()
        self._last_mouse = pos
        if self._program_active() and self.program.move(ev):
            return
        pr = self._press
        if pr:
            if not pr["dragging"]:
                if (pos - pr["at"]).manhattanLength() < DRAG_START_PX:
                    return
                pr["dragging"] = True
            hit = self._surface_under(pos.x(), pos.y(), pr["exclude"])
            if hit is None:
                return
            cell = self.session.cell
            obj = cell.get(pr["id"])
            cand = hit[0][:2] + pr["offset"]
            snap = snapping.snap_xy(cell, cand, obj.kind, obj.params, pr["exclude"],
                                    free=bool(ev.modifiers() & Qt.KeyboardModifier.AltModifier), hint=hit[1])
            self._guides = snap.guides
            if obj.kind == "camera":                       # a camera slides at its own height
                snap.pos = [snap.pos[0], snap.pos[1], float(obj.pose.pos[2])]
                snap.label = f"at {obj.pose.pos[2] * 1000:.0f} mm (set the height in the Inspector)"
            self.session.stack.execute(MoveObject(id=pr["id"], pos=snap.pos), merge=True)
            self.status.emit(f"{obj.name}  ·  x {snap.pos[0]*1000:.0f}  y {snap.pos[1]*1000:.0f} mm  ·  "
                             f"{snap.label}  ·  hold Alt to place freely")
            self.update()
            return
        h = max(1, self.height())
        buttons = ev.buttons()
        if buttons & Qt.MouseButton.LeftButton:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif buttons & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H
        else:
            return
        mujoco.mjv_moveCamera(self.session.engine.model, action, dx / h, dy / h, self.cam)
        self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if self._program_active() and self.program.release(ev):
            self.update()
            return
        if self._press and self._press["dragging"]:
            self.session.stack.end_merge()
        self._press = None
        self._guides = []
        self.update()

    # ------------------------------------------------------------------ library drag & drop
    def preview_drop(self, key: str, x: float, y: float, free: bool = False):
        """Show where library item ``key`` would land under widget pixel (x, y)."""
        item = ITEMS_BY_KEY.get(key)
        if item is None or self.scn is None:
            return None
        if item.kind == "gripper":
            return self._preview_gripper(item, x, y)
        hit = self._surface_under(x, y, set())
        if hit is None:
            self._preview = None
            self.update()
            return None
        snap = snapping.snap_xy(self.session.cell, hit[0][:2], item.kind, item.params, set(), free=free, hint=hit[1])
        self._preview = {"key": key, "kind": item.kind, "params": dict(item.params), "snap": snap}
        sup = self.session.cell.objects.get(snap.support or "")
        if sup is not None and sup.kind == "conveyor" and item.kind in PART_KINDS:
            # a part dropped on a belt: that conveyor brings this part from now on (PLAN §2.2)
            self._preview["feed"] = sup.id
            self.status.emit(f"Drop to make {sup.name} bring {item.title.lower()}s")
            self.update()
            return snap
        label = snap.label
        if item.kind == "robot" and snap.support is None and any(
                o.kind == "pedestal" for o in self.session.cell.objects.values()):
            label += " — drop it on a pedestal to mount it there"
        self.status.emit(f"{item.title}  ·  x {snap.pos[0]*1000:.0f}  y {snap.pos[1]*1000:.0f} mm  ·  {label}")
        self.update()
        return snap

    def _robot_near(self, x: float, y: float) -> str | None:
        """The robot under the cursor, else the one whose base is nearest the floor point."""
        oid, _ = self._pick(x, y)
        cell = self.session.cell
        if oid is not None and cell.objects[oid].kind == "robot":
            return oid
        robots = cell.robots()
        if not robots:
            return None
        o, d = self._ray(x, y)
        hit = self._hit_plane(o, d, 0.0)
        if hit is None:
            return robots[0].id if len(robots) == 1 else None
        best = min(robots, key=lambda r: np.linalg.norm(np.array(r.pose.pos[:2]) - hit[:2]))
        reach = ROBOTS[best.params["model"]].reach_m
        return best.id if np.linalg.norm(np.array(best.pose.pos[:2]) - hit[:2]) < reach + 0.5 else None

    def _preview_gripper(self, item, x: float, y: float):
        rid = self._robot_near(x, y)
        self._preview = {"key": item.key, "kind": "gripper", "params": dict(item.params), "robot": rid}
        if rid is None:
            self.status.emit(f"{item.title}  ·  drop it on a robot to mount it"
                             if self.session.cell.robots() else "Add a robot first, then drop the gripper on it")
        else:
            self.status.emit(f"{item.title}  ·  drop to mount it on {self.session.cell.get(rid).name}")
        self.update()
        return True

    def commit_drop(self) -> str | None:
        pv, self._preview = self._preview, None
        if pv and pv["kind"] == "gripper":
            self.update()
            if not pv.get("robot"):
                return None
            try:
                res = self.session.stack.run("mount_gripper", {"robot": pv["robot"], "gripper": pv["params"]["gripper"]})
            except CommandError as e:
                self.status.emit(str(e))
                return None
            self.set_selected(pv["robot"])
            self.gripper_mounted.emit(pv["robot"])
            msg = f"Mounted {res['title']} on {self.session.cell.get(pv['robot']).name}"
            if res.get("steps_refitted"):
                msg += f"  ·  {res['steps_refitted']} program steps re-fitted"
            if res.get("warnings"):
                msg += "  ·  ⚠ " + "; ".join(res["warnings"])
            self.status.emit(msg + "  ·  Ctrl+Z to undo")
            return pv["robot"]
        if not pv:
            return None
        if pv.get("feed"):
            try:
                self.session.stack.run("set_params", {"id": pv["feed"], "params": {"feed": pv["key"]}})
            except CommandError as e:
                self.status.emit(str(e))
                return None
            self.set_selected(pv["feed"])
            self.item_dropped.emit(pv["feed"])
            conv = self.session.cell.get(pv["feed"])
            self.status.emit(f"{conv.name} now brings {ITEMS_BY_KEY[pv['key']].title.lower()}s  ·  a photo-eye at "
                             "its end tells the robot when one is there  ·  Ctrl+Z to undo")
            self.update()
            return pv["feed"]
        try:
            pos = list(pv["snap"].pos)
            if pv["kind"] == "camera":
                pos[2] = 0.0                             # it hangs at its mount height, wherever it was dropped
            res = self.session.stack.run("add_object", {"item": pv["key"], "pos": pos})
        except CommandError as e:
            self.status.emit(str(e))
            return None
        self.set_selected(res["id"])
        self.item_dropped.emit(res["id"])
        if pv["kind"] == "camera":
            o = self.session.cell.get(res["id"])
            self.status.emit(f"Added {res['name']} at {o.pose.pos[2] * 1000:.0f} mm — "
                             + ("it looks straight down" if o.params.get("aim") is None else "it aims at the cell")
                             + "; its view is in the Inspector  ·  Ctrl+Z to undo")
        else:
            self.status.emit(f"Added {res['name']} {pv['snap'].label}  ·  drag it to adjust  ·  Ctrl+Z to undo")
        self.update()
        return res["id"]

    def cancel_drop(self) -> None:
        self._preview = None
        self.update()

    @staticmethod
    def _cad_file(md) -> str | None:
        """The first STEP / STL / OBJ file in a drag from Explorer, if any."""
        for url in md.urls() if md.hasUrls() else []:
            f = url.toLocalFile()
            if f.lower().endswith((".step", ".stp", ".stl", ".obj", ".ply")):
                return f
        return None

    def dragEnterEvent(self, ev) -> None:
        if self.editable and (ev.mimeData().hasFormat(ITEM_MIME) or self._cad_file(ev.mimeData())):
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev) -> None:
        if not ev.mimeData().hasFormat(ITEM_MIME):
            ev.acceptProposedAction()           # a CAD file: placed after the import dialog
            self.status.emit("Drop to import this CAD part here")
            return
        key = bytes(ev.mimeData().data(ITEM_MIME)).decode()
        p = ev.position()
        free = bool(ev.modifiers() & Qt.KeyboardModifier.AltModifier)
        if self.preview_drop(key, p.x(), p.y(), free) is not None:
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dragLeaveEvent(self, ev) -> None:
        self.cancel_drop()

    def dropEvent(self, ev) -> None:
        f = None if ev.mimeData().hasFormat(ITEM_MIME) else self._cad_file(ev.mimeData())
        if f:
            ev.acceptProposedAction()
            p = ev.position()
            self.cad_dropped.emit(f, p.x(), p.y())
        elif self.commit_drop():
            ev.acceptProposedAction()
        self.setFocus()

    # ------------------------------------------------------------------ camera helpers
    def frame(self, oid: str | None = None) -> None:
        """Point the camera at an object, or fit the whole cell."""
        cell = self.session.cell
        objs = [cell.get(oid)] if oid and oid in cell.objects else list(cell.objects.values())
        if not objs:
            self.cam.lookat[:] = [0, 0, 0.4]
            self.cam.distance = 4.0
        else:
            pts = []
            for o in objs:
                hx, hy = snapping.half_extents(o.kind, o.params)
                if o.kind == "robot":
                    reach = ROBOTS[o.params["model"]].reach_m
                    r, h = max(hx, 0.6 * reach), reach
                else:
                    r, h = max(hx, hy), snapping.height(o.kind, o.params)
                p = np.array(o.pose.pos, float)
                pts += [p - [r, r, 0], p + [r, r, h]]
            lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
            self.cam.lookat[:] = (lo + hi) / 2
            self.cam.distance = float(np.clip(1.25 * np.linalg.norm(hi - lo), 1.2, 25))
        self.update()

    def set_view(self, name: str) -> None:
        az, el = {"iso": (135, -22), "top": (90, -89), "front": (90, -8), "side": (180, -8)}[name]
        self.cam.azimuth, self.cam.elevation = az, el
        self.update()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self.program is not None:
            self.program.badges.setGeometry(self.rect())

    def wheelEvent(self, ev) -> None:
        steps = ev.angleDelta().y() / 120.0
        mujoco.mjv_moveCamera(self.session.engine.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0.0, 0.025 * steps, self.cam)  # wheel up = zoom in
        self.update()

    def keyPressEvent(self, ev) -> None:
        k, mods = ev.key(), ev.modifiers()
        sel = self.selected if self.selected in self.session.cell.objects else None
        run = self.session.stack.run
        if self._program_active() and self.program.key(ev):
            self.update()
            return
        try:
            if k == Qt.Key.Key_F:
                self.frame(sel)
            elif k == Qt.Key.Key_Escape and sel:
                self.set_selected(None)
            elif not (self.editable and sel):
                super().keyPressEvent(ev)
            elif k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                run("remove_object", {"id": sel})
                self.set_selected(None)
            elif k == Qt.Key.Key_R:
                run("rotate_object", {"id": sel, "degrees": -90 if mods & Qt.KeyboardModifier.ShiftModifier else 90})
            elif k == Qt.Key.Key_D and mods & Qt.KeyboardModifier.ControlModifier:
                self.set_selected(run("duplicate_object", {"id": sel})["id"])
            else:
                super().keyPressEvent(ev)
        except CommandError as e:
            self.status.emit(str(e))
        self.update()
