"""
End-to-end check of mcp_server.py through a real MCP stdio client.

    python scripts/mcp_smoke.py OUT_DIR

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
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")])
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


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "mcp_smoke_out")))
