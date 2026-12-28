# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows entry point for the standalone retopology release."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import CODES, Failure, ROOT, VERSION, envelope
import retopo_cli as rt

PRODUCTS = {p["id"]: p for p in json.loads((HERE / "registry.json").read_text("utf-8"))}
HELP = """blenderctl.ps1 [--blender EXE] [--compact] [--jobs-dir DIR] [--timeout SEC] COMMAND
  discover [--product ID] [--actions] [--action ID]    List operations
  examples                                            Create practice files
  retopo | retopo-person | retopo-queue | retopo-appearance  [--help]
Global options must precede COMMAND. Run from a writable checkout or portable bundle.
"""


def discover(binary, argv):
    parser = rt.Parser(prog="blenderctl.ps1 discover", allow_abbrev=False)
    parser.add_argument("--product", choices=list(PRODUCTS))
    parser.add_argument("--actions", action="store_true")
    parser.add_argument("--action")
    parser.add_argument("--query", "--goal")
    parser.add_argument("--edition")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)
    rt.require(args.offset >= 0 and args.limit > 0, "分页范围无效")
    rows, products = [], []
    for key, product in PRODUCTS.items():
        if args.product and key != args.product:
            continue
        if args.edition and args.edition not in product["editions"]:
            continue
        selected = []
        for entry in product["additional_actions"]:
            if args.action and args.action != entry["action_id"]:
                continue
            if args.query and args.query.casefold() not in json.dumps(entry, ensure_ascii=False).casefold():
                continue
            command = [str(ROOT / "blenderctl.ps1"), "--blender", str(binary), *entry["cli_command"].split()]
            selected.append(dict(entry, product=key, launchers=[dict(
                argv=command + ["--help"], command_argv=command, request_fields=entry.get("request_fields", {}))]))
        if selected:
            products.append(dict(id=key, editions=product["editions"], use_when=product["use_when"], count=len(selected)))
            rows.extend(selected)
    rt.require(not args.action or rows, "未找到匹配的操作")
    items = rows[args.offset:args.offset + args.limit] if not args.summary else []
    return dict(products=products, actions=dict(total=len(rows), items=items), host="5.3.0")


def examples(binary, version):
    rt.preflight(binary, version, rt.WORKBENCH, "examples")
    outputs = {}
    for name in ("Sleeve", "Calibration"):
        dest = rt.KIT / (name + ".blend")
        rt.require(dest.resolve() == dest, "练习件路径被重定向")
        if os.path.lexists(dest):
            rt.require(dest.is_file(), "练习件路径已占用")
            outputs[name] = dict(path=str(dest), created=False)
            continue
        with tempfile.TemporaryDirectory(dir=rt.KIT) as tmp:
            folder = Path(tmp)
            stage = folder / dest.name
            script = ROOT / "scripts" / (name.lower() + ".py")
            rt.worker(binary, folder, 120, script, [stage])
            rt.require(stage.is_file() and stage.stat().st_size, "未生成练习件")
            stage.rename(dest)
        outputs[name] = dict(path=str(dest), created=True)
    return outputs


def main(binary, argv):
    parser = rt.Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("--blender")
    parser.add_argument("--blender-version", default="5.3.0")
    parser.add_argument("--jobs-dir")
    parser.add_argument("--timeout")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--help", "-h", action="help")
    parser.add_argument("command", nargs="?", choices=["discover", "examples", *PRODUCTS])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parser.description = HELP
    if not argv or argv in (["--help"], ["-h"]):
        print(HELP)
        return 0
    opts = parser.parse_args(argv)
    version, key = opts.blender_version, opts.command
    rt.require(key and version == "5.3.0", "需要指定命令并使用 Blender 5.3.0")
    options = [f"--{k}={v}" for k, v in (("jobs-dir", opts.jobs_dir), ("timeout", opts.timeout)) if v is not None]
    if key in PRODUCTS:
        return rt.dispatch(binary, version, options, PRODUCTS[key], opts.args, compact=opts.compact)
    rt.require(not options, "此命令不接受 --jobs-dir 或 --timeout")
    if key == "discover":
        data = discover(binary, opts.args)
    else:
        rt.require(not opts.args, "examples 无需其他参数")
        data = examples(binary, version)
    print(json.dumps(envelope(key, data=data), indent=None if opts.compact else 2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:]))
    except Exception as exc:
        code = exc.code if isinstance(exc, Failure) else (
            "TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "INVALID_REQUEST")
        print(json.dumps(envelope(error=dict(code=code, message=str(exc))), ensure_ascii=False))
        sys.exit(CODES[code])
