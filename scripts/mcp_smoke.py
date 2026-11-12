"""
End-to-end check of mcp_server.py through a real MCP stdio client.

    python scripts/mcp_smoke.py OUT_DIR [--headless]

Builds a small cell the way Claude would, simulates it, renders it and
undoes a step. Prints which backend answered (desktop app or headless).
"""
from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


def _payload(res):
    out = []
    for c in res.content:
        if c.type == "text":
            try:
                out.append(json.loads(c.text))
            except ValueError:
                out.append(c.text)
        elif c.type == "image":
            out.append({"image_bytes": len(base64.b64decode(c.data)), "_data": c.data})
    if getattr(res, "isError", False) or getattr(res, "is_error", False):
        raise RuntimeError(out)
    return out[0] if len(out) == 1 else out


async def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = None
    if "--headless" in sys.argv:            # leave any running app alone
        import os
        env = {**os.environ, "CELLSIM_BACKEND": "headless"}
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")], env=env)
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = sorted(t.name for t in (await s.list_tools()).tools)
        print("tools:", ", ".join(tools))

        async def call(tool, **args):
            return _payload(await s.call_tool(tool, args))

        print("new_cell ->", await call("new_cell", name="MCP smoke cell"))
        lib = await call("list_library")
        print("library:", [i["item"] for i in lib["items"]])
        ped = await call("add_pedestal", height_mm=600)
        rob = await call("add_robot", model="UR10e", on=ped["id"])
        print("add_robot(on=pedestal) ->", rob)
        pal = await call("add_pallet", type="EUR", x_mm=0, y_mm=-950)
        for x in (-250, 250):
            await call("add_box", on=pal["id"], x_mm=x, y_mm=-950)
        await call("add_table", x_mm=1050, yaw_deg=90)
        print("set_object (taller pedestal) ->", (await call("set_object", id=ped["id"], height_mm=800))["params"])
        print("set_robot_model ->", (await call("set_robot_model", id=rob["id"], model="ur20e"))["params"])
        print("rotate_object ->", (await call("rotate_object", id=ped["id"], degrees=90))["carried"])
        print("simulate ->", await call("simulate", action="step", seconds=2.0))
        state = await call("get_state")
        print("backend:", state["backend"])
        for o in state["objects"]:
            print("  ", o["id"], o["kind"], o.get("model", o.get("size_mm")),
                  o.get("sim_pos_mm") or o["pose_mm_deg"]["pos"], o.get("joints_deg", ""))
        img = await call("render_view", width=800, height=500, azimuth_deg=120)
        (out_dir / "mcp_render.png").write_bytes(base64.b64decode(img["_data"]))
        print("render_view ->", img["image_bytes"], "bytes")
        print("move_object pedestal ->", (await call("move_object", id=ped["id"], x_mm=-300))["carried"])
        print("undo ->", await call("undo"))
        try:
            await call("add_robot", model="UR99")
        except RuntimeError as e:
            print("bad model rejected:", str(e)[:120])
        try:
            await call("add_box", on=rob["id"])
        except RuntimeError as e:
            print("box on a robot rejected:", str(e)[:120])

        # ---- Phase 2: program the robot the way Claude would
        await call("new_cell", name="MCP pick & place")
        ped = await call("add_pedestal")
        rob = await call("add_robot", model="UR10e", on=ped["id"])
        pal = await call("add_pallet", type="EUR", x_mm=0, y_mm=-950)
        tab = await call("add_table", x_mm=950)
        box = await call("add_box", on=tab["id"])
        pp = await call("generate_pick_place", part=box["id"], target=pal["id"])
        print("generate_pick_place ->", pp["titles"])
        prog = (await call("get_program"))["programs"][0]
        print("get_program -> cycle", prog["cycle_time_s"], "s;",
              [(st["title"], st["status"]) for st in prog["steps"]])
        print("check_reach far ->", await call("check_reach", x_mm=3000, y_mm=0, z_mm=900))
        print("jog_tool ->", (await call("jog_tool", x_mm=500, y_mm=400, z_mm=1000))["reach"])
        rep = await call("run_program")
        carton = next(p for p in rep["parts"] if p["id"] == box["id"])
        print("run_program -> cycle", rep["cycle_time_s"], "s, events",
              [e["event"] for e in rep["events"]], "carton at", carton["pos_mm"])
        img = await call("render_view", width=800, height=500, azimuth_deg=120)
        (out_dir / "mcp_program_render.png").write_bytes(base64.b64decode(img["_data"]))
        script = await call("export_urscript", path=str(out_dir / "pick_place.script"))
        print("export_urscript ->", script["written"], script["script"].count("movel("), "movel")

        # ---- Phase 3: parts — a generated STEP file imported by path, plus a bottle tray
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
        step = out_dir / "flange.step"
        w = STEPControl_Writer()
        w.Transfer(BRepPrimAPI_MakeCylinder(60.0, 25.0).Shape(), STEPControl_AsIs)
        w.Write(str(step))
        await call("clear_program")
        imp = await call("import_part", path=str(step), mass_kg=2.5, material="steel", on=tab["id"],
                         x_mm=950, y_mm=260)
        print("import_part ->", {k: imp[k] for k in ("item", "size_mm", "mass_kg", "collision")})
        part = imp["placed"]["id"]
        state = await call("get_state")
        print("  in MuJoCo:", next(o for o in state["objects"] if o["id"] == part)["mass_kg"], "kg")
        tray = await call("add_part", type="tray", rows=2, cols=3, on=pal["id"], x_mm=-300, y_mm=-1100)
        print("add_part tray ->", tray["id"])
        await call("generate_pick_place", part=part, target=pal["id"], x_mm=250, y_mm=-950)
        rep = await call("run_program")
        fin = next(p for p in rep["parts"] if p["id"] == part)
        print("run_program (STEP part) ->", [e["event"] for e in rep["events"]], "at", fin["pos_mm"],
              "knocked", rep["knocked_parts"])

        # ---- Phase 4: grippers — swap to a jaw for bottles, a custom CAD gripper, physical grasp
        await call("new_cell", name="MCP grippers")
        ped = await call("add_pedestal")
        rob = await call("add_robot", model="UR10e", on=ped["id"])
        tab = await call("add_table", x_mm=750)
        out_tab = await call("add_table", y_mm=950, yaw_deg=90)
        bottle = await call("add_part", type="can", on=tab["id"])
        wide = await call("add_part", type="bottle", on=tab["id"], x_mm=750, y_mm=-250)
        lib = await call("list_library")
        print("grippers:", [g["gripper"] for g in lib["grippers"]])
        await call("generate_pick_place", part=bottle["id"], target=out_tab["id"])
        await call("generate_pick_place", part=wide["id"], target=out_tab["id"], x_mm=150, y_mm=950)
        m = await call("mount_gripper", gripper="robotiq_2f85")
        print("mount_gripper robotiq ->", {k: m[k] for k in ("title", "tcp_mm", "mass_kg")},
              "refitted", m.get("steps_refitted"), "warnings", m.get("warnings"))
        prog = (await call("get_program"))["programs"][0]
        await call("remove_step", step=prog["steps"][-1]["step"])
        for st in prog["steps"][6:11][::-1]:
            await call("remove_step", step=st["step"])
        rep = await call("run_program")
        print("run_program (2F-85) ->", [(e["event"], e.get("grip_load_pct")) for e in rep["events"]],
              "bottle at", next(p for p in rep["parts"] if p["id"] == bottle["id"])["pos_mm"])
        try:
            await call("mount_gripper", gripper="bag_clamp")
            await call("generate_pick_place", part=bottle["id"], target=tab["id"])
        except RuntimeError as e:
            print("bag clamp on a bottle rejected:", str(e)[:110])
        import trimesh
        g = trimesh.creation.cylinder(radius=40, height=150)
        g.apply_translation([0, 0, 75])
        g.export(out_dir / "my_gripper.stl")
        imp = await call("import_gripper", path=str(out_dir / "my_gripper.stl"), type="vacuum", mass_kg=1.1,
                         name="My suction tool", mount_on=rob["id"])
        print("import_gripper ->", {k: imp[k] for k in ("gripper", "size_mm", "tcp_mm", "mass_kg")},
              "mounted", imp["mounted"]["title"])
        await call("mount_gripper", grasp_mode="physical")
        await call("set_program_settings", speed_pct=100)
        print("get_gripper ->", await call("get_gripper"))
        rep = await call("run_program")
        print("run_program (custom, physical) ->", [(e["event"], e.get("grip_load_pct")) for e in rep["events"]],
              "peak load", rep["robots"][0].get("peak_grip_load_pct"), "%")
        img = await call("render_view", width=800, height=500, azimuth_deg=120)
        (out_dir / "mcp_gripper_render.png").write_bytes(base64.b64decode(img["_data"]))

        # ---- Phase 5: a palletizing cell from tool calls — conveyor, preview, one Palletize card, run
        await call("new_cell", name="MCP palletizing")
        ped = await call("add_pedestal")
        rob = await call("add_robot", model="UR20", on=ped["id"])
        pal = await call("add_pallet", type="EUR", y_mm=-850)
        conv = await call("add_conveyor", x_mm=-600, y_mm=850, part="carton")
        await call("mount_gripper", gripper="vacuum_quad")
        prev = await call("preview_pallet", source=conv["id"], pallet=pal["id"], pattern="interlock", layers=5)
        print("preview_pallet ->", {k: prev[k] for k in ("boxes", "boxes_per_layer", "stack_height_mm",
                                                          "other_patterns", "warnings")})
        card = await call("palletize", pattern="interlock", layers=5)
        print("palletize ->", {k: card[k] for k in ("step", "boxes", "load_kg", "warnings")})
        st = (await call("get_program"))["programs"][0]["steps"][0]
        print("get_program ->", st["title"], "|", st["summary"], "|", st["status"], "|",
              st["seconds_per_box"], "s/box")
        await call("palletize", step=card["step"], layers=1, speed_pct=100)      # a quick physics check
        rep = await call("run_program")
        p = rep["pallets"][0]
        print("run_program (1 layer) ->", {k: p.get(k) for k in ("boxes_placed", "boxes_per_hour", "stable",
                                                                 "problems")},
              "fed", rep.get("parts_fed"), "waited", rep["robots"][0].get("waited_for_parts_s"), "s")
        img = await call("render_view", width=800, height=500, azimuth_deg=135)
        (out_dir / "mcp_pallet_render.png").write_bytes(base64.b64decode(img["_data"]))

        # ---- Phase 6a: cameras + AI pick — Claude looks through a camera and decides
        await call("new_cell", name="MCP AI pick")
        ped = await call("add_pedestal")
        await call("add_robot", model="UR10e", on=ped["id"])
        await call("mount_gripper", gripper="robotiq_2f85")
        tab = await call("add_table", x_mm=750)
        await call("add_part", type="can", on=tab["id"], x_mm=600, y_mm=200)
        red = await call("add_part", type="can", on=tab["id"], x_mm=850, y_mm=-200)
        await call("set_object", id=red["id"], color_hex="#d92626")
        out_tab = await call("add_table", y_mm=950, yaw_deg=90, name="Outfeed table")
        cam = await call("add_camera", kind="overhead", x_mm=500, y_mm=300, z_mm=2400)
        await call("set_wrist_camera", on=True)
        seen = await call("get_camera_image", camera=cam["id"])
        (out_dir / "mcp_camera_marks.png").write_bytes(base64.b64decode(seen[0]["_data"]))
        print("get_camera_image ->", [(m["mark"], m["name"], m.get("colour", m["kind"])) for m in seen[1]["marks"]])
        a = await call("ai_pick", instruction="pick the red can and put it on the outfeed table", planner="offline")
        print("ai_pick (offline) ->", a["summary"], "|", a["decision"]["reason"], "|", a["status"])
        silver = next(m["id"] for m in seen[1]["marks"] if m.get("colour") == "silver")
        b2 = await call("ai_pick", instruction="the other can too", part=silver, target=out_tab["id"],
                        reason="I can see it at mark 1")
        print("ai_pick (Claude decided over MCP) ->", b2["summary"], "|", b2["status"])
        rep = await call("run_program")
        print("run_program (AI picks) ->", [e["event"] for e in rep["events"]], "knocked", rep["knocked_parts"])


if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    asyncio.run(main(Path(pos[0] if pos else "mcp_smoke_out")))
