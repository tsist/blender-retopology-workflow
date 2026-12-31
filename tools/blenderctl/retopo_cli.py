"""Synchronous offline retopology. Only trusted, fixed workers can enter Blender."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

from protocol import CODES, DEFAULT_JOBS, Failure, ROOT, envelope

KIT = Path(__file__).resolve().with_name("retopo_runtime")
WORKBENCH = "retopo"
PERSON = "retopo-person"
QUEUE = "retopo-queue"
APPEARANCE = "retopo-appearance"
BENCH_FILES = (
    "01/retopology/__init__.py", "01/retopology/regions.py",
    "02/candidates/__init__.py", "02/quality/__init__.py", "03/lathe/__init__.py",
    "04/rt_workbench/__init__.py", "04/rt_workbench/contract.py",
    "04/rt_workbench/core.py", "04/rt_workbench/geometry.py", "04/worker.py",
    "04/rt_workbench/repatch.py", "04/rt_workbench/transitions.py", "04/rt_workbench/charts.py",
    "04/rt_workbench/fidelity.py", "04/rt_workbench/surface_fit.py",
)
PERSON_FILES = ("worker.py", "appearance_guard.py", "wrap_surface.py", "reflow.py")
FLAGS = ("--factory-startup", "--offline-mode", "--disable-autoexec")
ADAPTER = "1.3.0"
BLENDER_SHA256 = "6670c69fbb562c0fd1fae1e35f5413a90781cdf7d44af151ee4c9c3b82a38174"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_files(base, names):
    for name in names:
        path = base / name
        if not path.is_file():
            raise Failure("NOT_FOUND", f"缺少运行依赖 {path}")


def preflight(binary, version, domain, command):
    if (os.name != "nt" or version != "5.3.0" or digest(binary) != BLENDER_SHA256 or
            sys.version_info[:2] != (3, 13) or
            Path(sys.executable).resolve() != (binary.parent / "5.3/python/bin/python.exe").resolve()):
        raise Failure("UNSUPPORTED", "需要已核对的 Blender 5.3.0 (02f0899d78e3) 及配套 Python 3.13")
    if domain == QUEUE and command in ("status", "cancel"):
        return
    import numpy
    if (numpy.__version__ != "2.3.4" or
            not Path(numpy.__file__).resolve().is_relative_to((binary.parent / "5.3/python").resolve())):
        raise Failure("UNSUPPORTED", "需要所选宿主内置的 NumPy 2.3.4")
    if domain == WORKBENCH:
        require_files(KIT, BENCH_FILES)
        if command == "open":
            require_files(KIT, (*PERSON_FILES, "04/startup.py", "04/rt_workbench/panel.py", "person_panel.py"))
    elif domain == PERSON:
        require_files(KIT, PERSON_FILES)
    elif domain == APPEARANCE:
        require_files(KIT, ("06/diagnose.py", "06/surface06.py", "06/uv06.py", "06/uv_metrics.py"))


def writable(path, *, jobs=False):
    """Resolve junctions before checking the allowed trees. Never follow an existing output link."""
    raw = Path(path)
    require(not raw.drive or raw.drive.upper() == ROOT.drive.upper(), "限本地项目路径")
    require(not os.path.isreserved(raw) and ":" not in str(raw)[len(raw.drive):], "无效写入路径")
    resolved = raw.resolve()
    bases = (ROOT / "work", ROOT / "runtime/audit") + ((DEFAULT_JOBS,) if jobs else ())
    if not any(resolved.is_relative_to(base) for base in bases):
        raise ValueError("写入限项目 work 或 runtime/audit 内的独立目录")
    if not jobs:
        require(resolved.suffix.lower() == ".blend" and resolved.parent.is_dir()
                and not os.path.lexists(raw) and not os.path.lexists(resolved), "需要已有父目录下全新的 .blend 路径")
    return resolved


def unique(pairs):
    mapping = dict(pairs)
    require(len(mapping) == len(pairs), "请求字段重复")
    return mapping


def read_request(path, domain, *, preview=False):
    require(path.is_file() and path.stat().st_size <= (8_000_000 if domain == WORKBENCH else 8 * 1024**2),
            "请求文件无效或过大")
    if domain == PERSON:
        require(path.is_absolute() and path.resolve().is_relative_to(ROOT) and path.suffix.lower() == ".json",
                "角色请求须为项目内绝对 JSON 路径")
    doc = json.loads(path.read_text("utf-8-sig"), object_pairs_hook=unique)
    require(type(doc) is dict, "请求须为 JSON 对象")
    json.dumps(doc, allow_nan=False)
    if domain == PERSON:
        require(doc.get("action") in ("fit", "refit", "loft"), "需要单项 fit、refit 或 loft")
    else:
        steps = doc.get("actions")
        require(set(doc) == {"actions"} and type(steps) is list and 1 <= len(steps) <= 80,
                "仅接受包含 1–80 项的 actions 数组")
        contract = importlib.import_module("retopo_runtime.04.rt_workbench.contract")
        for step in steps:
            op = contract.validate(step)
            require(op != "mark" or step.get("mode") == "clear" or step.get("ids"), "后台标记需要 ids")
        if preview:
            require(steps[-1]["action"] == "patch_preview", "preview 的末项须为 patch_preview")
            require(all(s["action"] == "mark" or (i == 0 and s["action"] == "start")
                        for i, s in enumerate(steps[:-1])), "预览前只允许开头的 start 和 mark")
        else:
            require(all(s["action"] != "patch_preview" for s in steps),
                    "只读 patch_preview 请使用 retopo preview，另存副本使用 patch_apply")
    return doc


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(product, args):
    domain = product["id"]
    parser = Parser(prog="blenderctl.ps1 " + domain, allow_abbrev=False, description=product["use_when"])
    if domain == QUEUE:
        # The queue owns argument validation. Render its help without loading worker dependencies.
        if not args or args in (["-h"], ["--help"]) or (len(args) == 2 and args[-1] in ("--help", "-h")):
            rows = [row for row in product["additional_actions"] if len(args) < 2 or
                    row["action_id"] == domain + "." + args[0]]
            require(rows, "未知队列命令")
            print(product["use_when"])
            for row in rows:
                print(row["cli_command"], row["cli_parameter"], " ", row["label"])
            return None
        return argparse.Namespace(command=args[0])
    sub = parser.add_subparsers(dest="command", required=True)
    if domain in (WORKBENCH, PERSON):
        description = sub.add_parser("describe", allow_abbrev=False, help="列出请求字段与适用范围")
        description.add_argument("--action")
        kind = "actions 数组，逐项指定 action" if domain == WORKBENCH else "单个 action，fit / refit / loft"
        run = sub.add_parser("run", allow_abbrev=False, description=kind, help="另存副本并在独立进程核对")
        commands = [run]
        if domain == WORKBENCH:
            run.epilog = ("patch_apply 须重放预览参数。mode=rim_fit 在应用时绑定二级细分与几何节点，"
                          "贴合偏差超限则拒绝。修改拓扑须退回重做。")
            commands.append(sub.add_parser(
                "preview", allow_abbrev=False, help="只读预览选区重铺方案",
                description="可先 start、mark，末项 patch_preview。返回 data.preview，不写工程。"
                            "倒角与顶环用 mode=rim，需细分贴合时用 mode=rim_fit，二者仅预览控制笼。"
                            "扭曲槽壁用 mode=faceted。"
                            "参数说明见 retopo describe --action patch_preview。"))
        for command in commands:
            command.add_argument("project", type=Path, metavar="FILE")
            command.add_argument("--expected-sha256", required=True, help="inspect 返回的 data.input_sha256")
            command.add_argument("--request", required=True, type=Path, help="UTF-8 JSON，" + kind)
        run.add_argument("--output", required=True, type=Path, help="work 或 runtime/audit 下全新的 .blend 路径")
    if domain == WORKBENCH:
        sub.add_parser("open", help="打开独立双面板窗口，退出时返回副本路径").add_argument("project", type=Path)
    inspect = sub.add_parser("inspect", help="读取工程，不写入源文件")
    inspect.add_argument("project", type=Path, metavar="FILE")
    if domain == APPEARANCE:
        inspect.add_argument("sha256", metavar="SHA256")
        inspect.add_argument("mesh", metavar="MESH")
    if domain == PERSON:
        inspect.add_argument("mesh", metavar="MESH", nargs="?")
    if not args:
        parser.print_help()
        return None
    return parser.parse_args(args)


def describe(product, action):
    domain = product["id"]
    version, = product["editions"]
    actions = []
    for row in product["additional_actions"]:
        name = row["action_id"].split(".")[-1]
        if not action or action in (name, row["action_id"]):
            actions.append(dict(action_id=row["action_id"], action=name, fields=row.get("fields", []),
                                description=row["label"], usage=row["cli_command"] + " " + row["cli_parameter"]))
    require(actions, "未知操作")
    data = dict(product=domain, edition=version, version=version, host="5.3.0", actions=actions)
    if domain == WORKBENCH:
        contract = importlib.import_module("retopo_runtime.04.rt_workbench.contract")
        data.update(ok=True, kinds=contract.KINDS, commands=["retopo describe [--action NAME]", "retopo inspect FILE",
                    "retopo preview FILE --expected-sha256 SHA --request INPUT.json",
                    "retopo run FILE --expected-sha256 SHA --request INPUT.json --output NEW.blend", "retopo open FILE"],
                    template={"actions": [{"action": "start", "object": "Sleeve"}, {"action": "ring", "segments": 48,
                                                                                      "diameter_mm": 2}]})
        if any(a["action"] in ("patch_preview", "patch_apply") for a in actions):
            demo = dict(action="patch_preview", seed_face=0, angle_deg=20, size_mm=2.75)
            data["patch"] = dict(
                preview={"actions": [{"action": "start", "object": "Sleeve"}, demo]},
                selection="faces、seed_face + angle_deg 或当前坏区标记。已有工作台时省略 start。",
                layout="mode 默认 auto，只在 strip、transition 之间选。rim、rim_fit 和 faceted 必须显式指定。"
                       "普通面带按 rows 或 size_mm 分排。axis 为世界方向，"
                       "sides 为两条同向的顶点号链。候选数 limit 为 1–8。",
                rim="mode=rim 保留内外圈。选中完整倒角和顶部平环，或将 seed_face 放在平环上，"
                    "向外扩一圈倒角。rows 只控制平环过渡排数，默认估算至少 5 排。请核对扩选范围。",
                rim_fit="mode=rim_fit 沿用 rim 选区、排数与控制笼方案。预览各项 options[].profile 均为 rim，"
                        "max_sample_mm 仅表示控制笼偏差。max_error_mm 须大于 0，默认及上限均为 0.01 毫米。"
                        "仅 patch_apply 绑定二级细分（SUBSURF）与几何节点并验收实际贴合偏差，超限拒绝。"
                        "读取 state.last.fit.bound_mm 和 state.last.editable_loops。只接收固定拓扑的移点，改线先退回。",
                faceted="mode=faceted 适用于扭曲槽壁，沿原网格的 loop_triangles 重铺并保留内外圈。"
                        "固定 3 排，省略 rows 与 size_mm，面数会增加。",
                avoidance="avoid_edges、avoid_faces 或世界坐标 avoid_points（米）。clearance_mm 单位为毫米。",
                preservation="双向采样 max_error_mm 默认 0.01 毫米。carry_crease=true 仅允许平面过渡延用区内一致的正折痕值。",
                result="核对 selected 面数、selected_faces 和 boundary_segments。options 每稿返回 rows 排数、"
                       "quads 四边面数、max_sample_mm 最大采样偏差和 near_poles 未满足软避让的极点数。"
                       "确认范围和误差后再提交，应用后读 state.last.patch_faces 复查。",
                apply="确认 data.preview.options 后，保留输入、前置步骤与参数。将末项改为 patch_apply，"
                      "传入 data.preview.token 和所选方案的整数 id 作为 choice，使用 retopo run 另存。",
            )
            if action:
                data["template"] = data["patch"]["preview"]
                if actions[0]["action"] == "patch_apply":
                    data["template"] = {"actions": [
                        dict(action="start", object="Sleeve"),
                        dict(demo, action="patch_apply", token="<data.preview.token>", choice=0),
                    ]}
    else:
        data.update(usage={a["action"]: a["usage"].removeprefix(domain + " ") for a in actions},
                    source="absolute project .blend", request="UTF-8 JSON, one action")
    return data


def worker(binary, folder, timeout, script, argv, *, project=None, marker=None):
    cmd = [binary, "-b", *FLAGS, "-t", "4", "--python-exit-code", "1"]
    if project:
        cmd.append(project)
    cmd += ["-P", KIT / script, "--", *argv]
    cp = subprocess.run(cmd, env=dict(os.environ, TEMP=str(folder), TMP=str(folder), PYTHONDONTWRITEBYTECODE="1"),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    if cp.returncode or marker:
        lines = cp.stdout.decode("utf-8", "replace").splitlines()
        results = [line[len(marker):] for line in lines if marker and line.startswith(marker)]
        if cp.returncode or len(results) != 1:
            # Blender mixes progress, exception and shutdown messages on stdout.
            detail = next((line for line in reversed(lines)
                           if not line.startswith("Error: script failed") and
                           line.partition(":")[0].endswith(("Error", "Exception", "Failure"))), None)
            raise ValueError(f"{script} ({cp.returncode}) " + (detail or "\n".join(lines[-12:]))[-1200:])
        return json.loads(results[0])


def launch_gui(binary, folder, project, state):
    sessions = state / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    target = sessions / f"{project.stem}-{uuid.uuid4().hex}.blend"
    env = dict(os.environ, TEMP=str(folder), TMP=str(folder), PYTHONDONTWRITEBYTECODE="1",
               BLENDER_USER_CONFIG=str(folder), BLENDER_USER_EXTENSIONS=str(folder), BLENDER_USER_SCRIPTS=str(folder))
    cp = subprocess.run([binary, *FLAGS, project, "--python-exit-code", "1", "-P", KIT / "04/startup.py", "--", target],
                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if cp.returncode or not target.is_file():
        raise Failure("WORKER_FAILED", "未确认独立窗口副本 " + str(target) + " " + cp.stdout.decode("utf8", "replace")[-1000:])
    return dict(ok=True, copy=str(target))


def process(domain, binary, state, timeout, args):
    project = args.project.resolve(strict=True)
    require(project.is_file() and project.suffix.lower() == ".blend" and project.drive.upper() == ROOT.drive.upper(),
            "需要本地 .blend 文件")
    if domain == PERSON:
        require(args.project.is_absolute() and project.is_relative_to(ROOT), "角色输入限项目内绝对路径")
    key = digest(project)
    writing = args.command == "run"
    preview = args.command == "preview"
    if writing or preview:
        require(args.expected_sha256.lower() == key, "文件版本已改变，请重新 inspect")
        if writing:
            require(domain != PERSON or args.output.is_absolute(), "角色输出请用绝对路径")
            dest = writable(args.output)
        doc = read_request(args.request, domain, preview=preview)
    elif domain == APPEARANCE:
        require(args.sha256.lower() == key, "Source revision changed")
    jobs = state / "jobs" / domain
    jobs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offline-", dir=jobs) as tmp:
        folder = Path(tmp)
        if args.command == "open":
            return launch_gui(binary, folder, project, state)
        if domain == APPEARANCE:
            inventory = worker(binary, folder, timeout, "06/diagnose.py", [project, key, args.mesh], marker="RT06 ")
            require(digest(project) == key, "读取期间文件改变")
            return inventory

        def call(source, tag, payload):
            if domain == PERSON:
                (folder / "op.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
                return worker(binary, folder, timeout, "worker.py", [folder], project=source, marker="RTPERS ")
            request, result = folder / (tag + ".json"), folder / (tag + "-result.json")
            request.write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
            worker(binary, folder, timeout, "04/worker.py", [request, result], project=source)
            response = json.loads(result.read_text("utf8"))
            require(response.get("ok"), response.get("error", "工作台执行失败"))
            return response

        if preview:
            # No 'stage' is supplied. Any temporary start/mark actions vanish with Blender.
            out = call(project, "preview", doc)
            require(digest(project) == key, "预览期间文件改变，请重新 inspect")
            result = out["events"][-1]["result"]
            return dict(ok=True, build=out["build"], input_sha256=key, persisted=False,
                        preview=result, events=out["events"])
        if not writing:
            request = {"actions": []} if domain == WORKBENCH else dict(action="inspect", object=args.mesh)
            out = call(project, "inspect", request)
            require(key == digest(project), "读取期间文件改变")
            return dict(out, input_sha256=key)

        # Workbench relative asset paths are remapped at save time. Stage beside the destination.
        stage = dest.parent / (".rt-" + uuid.uuid4().hex + ".blend") if domain == WORKBENCH else folder / "work.blend"
        try:
            out = call(project, "build", dict(doc, stage=str(stage)) if domain == WORKBENCH else doc)
            checksum = digest(stage)
            if domain == WORKBENCH:
                call(stage, "verify", {"actions": [], "verify": out["state"]})
            else:
                mesh = call(stage, "verify", dict(action="inspect", object=out["mesh"]["name"]))["mesh"]
                require(mesh == out["mesh"] and mesh["visible"] and mesh["renders"], "重开后角色或渲染可见性不符")
            require(key == digest(project) and checksum == digest(stage), "核对期间文件改变")
            require(os.name == "nt" and writable(dest) == dest, "拒绝覆盖目标")
            stage.rename(dest)  # Windows fails if a different writer claimed the name.
            return dict(out, input_sha256=key, output=str(dest), sha256=checksum, reopened=True)
        finally:
            stage.unlink(missing_ok=True)


def dispatch(binary, version, options, product, args, *, compact=False):
    domain = product["id"]
    edition, = product["editions"]
    command = domain + "." + (args[0] if args else "help")
    try:
        for item in options:
            if not item.startswith(("--jobs-dir=", "--timeout=")):
                raise Failure("UNSUPPORTED", f"{domain} 不支持 {item.split('=')[0]}，仅支持同步执行")
        values = dict(item.split("=", 1) for item in options)
        if args == ["--version"]:
            print(edition)
            return 0
        parsed = parse(product, args)
        if parsed is None:
            return 0
        if "--timeout" in values and (domain == QUEUE or parsed.command not in ("inspect", "preview", "run")):
            raise Failure("UNSUPPORTED", "仅后台 inspect、preview 和非队列 run 接受 --timeout，队列请用清单 timeout_s")
        timeout = float(values.get("--timeout", 1500 if domain == PERSON else 180))
        require(math.isfinite(timeout) and timeout > 0, "需要正数秒数")
        code = 0
        if parsed.command == "describe" and domain in (WORKBENCH, PERSON):
            data = describe(product, parsed.action)
        else:
            require(values.get("--jobs-dir", True), "--jobs-dir 不能为空")
            state = writable(Path(values.get("--jobs-dir", DEFAULT_JOBS)) / "retopology", jobs=True)
            for name in ("jobs", "queues", "sessions", f"jobs/{domain}", "jobs/queue"):
                require((state / name).resolve() == state / name, "不接受重定向状态目录")
            host = Path(binary).resolve(strict=True)
            preflight(host, version, domain, parsed.command)
            if domain == QUEUE:
                batch = importlib.import_module("retopo_runtime.05.batch")
                data, code = batch.dispatch(args, host, state)
            else:
                data = process(domain, host, state, timeout, parsed)
        payload = envelope(command, data=data, artifacts={k: data[k] for k in ("output", "copy") if k in data})
        payload.update(edition=edition, adapter=ADAPTER)
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=None if compact else 2))
        return code
    except SystemExit as exc:  # argparse --help
        return exc.code
    except subprocess.TimeoutExpired as exc:
        raise Failure("TIMEOUT", f"{command} 超过每进程 {exc.timeout} 秒限制，已中止") from exc
    except Failure:
        raise
    except (ImportError, FileNotFoundError) as exc:
        raise Failure("NOT_FOUND", f"{command}: {exc}") from exc
    except Exception as exc:
        # Queue and Blender failures share a machine-readable public contract.
        print(json.dumps(envelope(command, error={"code": "INVALID_REQUEST", "message": str(exc)}), ensure_ascii=False))
        return CODES["INVALID_REQUEST"]
