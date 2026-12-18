"""Choose which trained model the agent plays on the phone, over adb.

    python tools/phone_model.py list                      # models on the phone, * = active
    python tools/phone_model.py install export/foo.onnx   # copy a model (and its .json) to the phone
    python tools/phone_model.py use foo                   # make it the active model

The agent app reads files/models/active.txt every few seconds and swaps the model
without stopping play. Models bundled in the APK (export/*.onnx at build time) can
be used by name without installing. Set ADB or ANDROID_SERIAL to pick the adb binary
or the device.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG = "dev.blocknightagent.agent"
MODELS = "files/models"
TMP = "/data/local/tmp"


def adb_path() -> str:
    if os.environ.get("ADB"):
        return os.environ["ADB"]
    found = shutil.which("adb")
    if found:
        return found
    sdk = Path(os.environ.get("LOCALAPPDATA", "")) / "Android/Sdk/platform-tools/adb.exe"
    if sdk.exists():
        return str(sdk)
    sys.exit("adb not found: put it on PATH or set ADB")


def adb(*args: str, check: bool = True) -> str:
    env = dict(os.environ, MSYS_NO_PATHCONV="1")  # keep Git Bash from rewriting device paths
    r = subprocess.run([adb_path(), *args], capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        sys.exit(f"adb {' '.join(args)} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def run_as(cmd: str, check: bool = True) -> str:
    return adb("shell", f"run-as {PKG} sh -c '{cmd}'", check=check)


def bundled() -> list[str]:
    root = Path(__file__).resolve().parents[1] / "export"
    return sorted(p.stem for p in root.glob("*.onnx"))


def cmd_list(_: argparse.Namespace) -> None:
    installed = run_as(f"ls {MODELS} 2>/dev/null", check=False).split()
    names = sorted({n[:-5] for n in installed if n.endswith(".onnx")})
    active = run_as(f"cat {MODELS}/active.txt 2>/dev/null", check=False).strip() or "value_v1"
    print(f"active: {active}")
    for n in names:
        print(f"{'*' if n == active else ' '} {n} (installed)")
    for n in bundled():
        if n not in names:
            print(f"{'*' if n == active else ' '} {n} (bundled, if the installed APK was built with it)")


def cmd_install(a: argparse.Namespace) -> None:
    onnx = Path(a.onnx)
    if onnx.suffix != ".onnx" or not onnx.exists():
        sys.exit(f"{onnx} is not an .onnx file")
    files = [onnx] + ([onnx.with_suffix(".json")] if onnx.with_suffix(".json").exists() else [])
    if len(files) == 1:
        print("warning: no .json beside it, so the phone assumes a 16-input lines model", file=sys.stderr)
    run_as(f"mkdir -p {MODELS}")
    for f in files:
        adb("push", str(f), f"{TMP}/{f.name}")
        adb("shell", f"chmod 644 {TMP}/{f.name}")
        run_as(f"cp {TMP}/{f.name} {MODELS}/{f.name}")
        adb("shell", f"rm {TMP}/{f.name}")
    print(f"installed {onnx.stem}")
    if a.use:
        cmd_use(argparse.Namespace(name=onnx.stem))


def cmd_use(a: argparse.Namespace) -> None:
    run_as(f"mkdir -p {MODELS} && echo {a.name} > {MODELS}/active.txt")
    print(f"active model is now {a.name} (the agent switches within a few seconds)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    i = sub.add_parser("install")
    i.add_argument("onnx")
    i.add_argument("--use", action="store_true", help="also make it the active model")
    i.set_defaults(fn=cmd_install)
    u = sub.add_parser("use")
    u.add_argument("name")
    u.set_defaults(fn=cmd_use)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
