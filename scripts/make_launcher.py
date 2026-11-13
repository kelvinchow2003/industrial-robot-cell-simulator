"""
Build CellSim.exe — a small Windows launcher for this PC — and Desktop / Start-menu shortcuts.

    .venv/Scripts/python.exe scripts/make_launcher.py [--no-shortcuts]

The exe is tiny: it finds this project (the folder holding ``.venv`` and ``cellsim``),
starts ``pythonw -m cellsim.app`` there without a console window, and passes on any
arguments (so dropping a .cell file on it opens that cell). If the app crashes, it
shows the error and writes it to ``%APPDATA%/CellSim/last_crash.log``.

It always runs the current code in the project, so there's nothing to rebuild after
changes. It is compiled with the C# compiler that ships with Windows (.NET Framework 4).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICON = ROOT / "assets" / "ui" / "cellsim.ico"
EXE = ROOT / "CellSim.exe"
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")

LAUNCHER_CS = r"""
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("CellSim")]
[assembly: System.Reflection.AssemblyProduct("CellSim robot cell simulator")]

static class Launcher {
    [STAThread]
    static int Main(string[] args) {
        string here = AppDomain.CurrentDomain.BaseDirectory, root = null;
        for (var d = new DirectoryInfo(here); d != null; d = d.Parent) {
            if (File.Exists(Path.Combine(d.FullName, ".venv", "Scripts", "pythonw.exe"))
                && Directory.Exists(Path.Combine(d.FullName, "cellsim"))) { root = d.FullName; break; }
        }
        if (root == null) {
            MessageBox.Show("Can't find the CellSim project (a folder with .venv and cellsim) at or above\n" + here,
                            "CellSim", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        var cmd = new StringBuilder("-m cellsim.app");
        foreach (var a in args) cmd.Append(" \"").Append(a.Replace("\"", "\\\"")).Append("\"");
        var psi = new ProcessStartInfo(Path.Combine(root, ".venv", "Scripts", "pythonw.exe"), cmd.ToString());
        psi.WorkingDirectory = root;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        psi.RedirectStandardError = true;
        psi.RedirectStandardOutput = true;
        var log = new StringBuilder();
        Process p;
        try { p = Process.Start(psi); }
        catch (Exception e) {
            MessageBox.Show("Couldn't start CellSim: " + e.Message, "CellSim", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        p.ErrorDataReceived += (s, e) => { if (e.Data != null) lock (log) {
            log.AppendLine(e.Data);
            if (log.Length > 400000) log.Remove(0, 200000);
        } };
        p.OutputDataReceived += (s, e) => { };
        p.BeginErrorReadLine();
        p.BeginOutputReadLine();
        p.WaitForExit();
        if (p.ExitCode != 0) {
            string text;
            lock (log) text = log.ToString();
            string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "CellSim");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "last_crash.log");
            File.WriteAllText(path, text);
            string tail = text.Length > 1500 ? "..." + text.Substring(text.Length - 1500) : text;
            MessageBox.Show("CellSim stopped unexpectedly (exit code " + p.ExitCode + ").\n\n" + tail +
                            "\n\nFull log: " + path, "CellSim", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return p.ExitCode;
    }
}
"""


def make_icon() -> Path:
    """The app's mark: a white diamond on a blue rounded square (as in the top bar)."""
    from PIL import Image, ImageDraw
    big = 512
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([16, 16, big - 16, big - 16], radius=110, fill=(31, 111, 235, 255))
    c, r = big / 2, big * 0.27
    d.polygon([(c, c - r), (c + r, c), (c, c + r), (c - r, c)], fill=(255, 255, 255, 255))
    ICON.parent.mkdir(parents=True, exist_ok=True)
    im.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return ICON


def build_exe() -> Path:
    if not CSC.exists():
        raise SystemExit(f"The C# compiler isn't at {CSC} (it comes with .NET Framework 4 on Windows)")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "launcher.cs"
        src.write_text(LAUNCHER_CS, encoding="utf-8")
        r = subprocess.run([str(CSC), "/nologo", "/target:winexe", "/optimize+", f"/win32icon:{ICON}",
                            "/reference:System.Windows.Forms.dll", f"/out:{EXE}", str(src)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("Compiling the launcher failed:\n" + r.stdout + r.stderr)
    return EXE


def make_shortcuts() -> list[str]:
    """CellSim.lnk on the Desktop and in the Start menu (Windows Script Host, no extra packages)."""
    ps = f"""
$ws = New-Object -ComObject WScript.Shell
$out = @()
foreach ($dir in @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) '')) ) {{
  $lnk = $ws.CreateShortcut((Join-Path $dir 'CellSim.lnk'))
  $lnk.TargetPath = '{EXE}'
  $lnk.WorkingDirectory = '{ROOT}'
  $lnk.IconLocation = '{ICON},0'
  $lnk.Description = 'CellSim robot cell simulator'
  $lnk.Save()
  $out += $lnk.FullName
}}
$out -join "`n"
"""
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("Making the shortcuts failed:\n" + r.stderr)
    return [line for line in r.stdout.splitlines() if line.strip()]


def main() -> None:
    print("icon:", make_icon())
    print("launcher:", build_exe())
    if "--no-shortcuts" not in sys.argv:
        for s in make_shortcuts():
            print("shortcut:", s)


if __name__ == "__main__":
    main()
