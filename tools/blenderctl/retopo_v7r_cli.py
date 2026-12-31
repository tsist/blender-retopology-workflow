"""Offline V7R workbench. Leave earlier public adapters byte-identical."""
import argparse,json,math,os,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import ROOT
from retopo_cli import WORKBENCH, digest, writable, preflight, require
from retopo_lod_worker import worker
GAME='04/rt_workbench/v7r/runner.py'

def game_levels(binary, state, timeout, args):
    path = args.project.resolve(strict=True)
    require(path.drive.upper() == ROOT.drive.upper() and path.is_file()
            and path.suffix.lower() in (".stl", ".ply"), "需要本地二进制 STL 或 PLY")
    sha = digest(path)
    require(sha == args.expected_sha256.lower(), "原始文件版本不符")
    dest = writable(args.output, jobs=True)
    require(args.output.is_absolute() and not os.path.lexists(args.output)
            and dest.parent.is_dir() and any(dest.is_relative_to(ROOT / d) for d in ("work", "runtime/audit"))
            and not state.is_relative_to(dest), "需要已存在父目录下的全新绝对目录")
    require(args.span_mm and math.isfinite(args.span_mm) and args.span_mm > 0, "missing or invalid reference length")
    params = json.dumps(dict(sha256=sha, span_mm=args.span_mm, unit=args.unit, stitch=args.stitch, study=args.study))
    jobs = state / "jobs" / WORKBENCH
    jobs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lod-", dir=jobs) as tmp:
        work = Path(tmp)
        candidate = work / "payload"
        candidate.mkdir()
        argv = [path, candidate, params]
        made = worker(binary, work, timeout, GAME, ["build", *argv], marker="RTV7R ")
        project = candidate / "Levels.blend"
        checked = worker(binary, work, timeout, GAME, ["check", *argv], project=project, marker="RTV7R ")
        require(checked["reopened"] and checked["blend"] == made["blend"] == digest(project)
                and checked["manifest"] == made["manifest"] == digest(candidate / "manifest.json")
                and sha == digest(path), "重开核验不一致")
        for row in json.loads((candidate / "manifest.json").read_bytes())["levels"]:
            require(digest(candidate / (row["label"] + ".glb")) == row["export"]["sha256"], "导出被改动")
        require(not os.path.lexists(dest) and writable(args.output, jobs=True) == dest, "目标已改变")
        candidate.rename(dest)
        return dict(checked, ok=True, output=str(dest), input_sha256=sha)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',action='store_true')
    parser.add_argument('--project',type=Path)
    parser.add_argument('--unit',type=str)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--span-mm',type=float)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--jobs',type=Path,required=True)
    parser.add_argument('--timeout',type=int,required=True)
    parser.add_argument('--stitch',action='store_true')
    args=parser.parse_args()
    args.study=False
    binary=Path(sys.executable).resolve().parents[3]/'blender.exe'
    require(args.timeout>0,'positive timeout required')
    state=writable(args.jobs,jobs=True)
    require(state.is_relative_to(ROOT/'runtime/audit') and args.jobs.is_absolute(),'use project audit folder')
    for k in ['PYTHONPATH','PYTHONHOME','PYTHONUSERBASE']:os.environ.pop(k,None)
    os.environ.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',TEMP=str(state),TMP=str(state))
    preflight(binary,'5.3.0',WORKBENCH,'lod')
    for d in [state/'jobs',state/'jobs'/WORKBENCH]:
        require(d.resolve()==d,'unexpected jobs redirection')
    if args.host:
        import numpy
        state.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=state) as scratch:
            result=worker(binary,scratch,args.timeout,GAME,['host'],marker='RTV7R ')
        require(Path(result['numpy_file'])==Path(numpy.__file__).resolve(),'host numpy mismatch')
        return dict(ok=True,host=result,launcher=sys.executable)
    require(args.project and args.unit in ('m','mm') and args.expected_sha256 and args.output,'missing source, unit, hash or destination')
    return game_levels(binary,state,args.timeout,args)

if __name__=='__main__':
    try:print(json.dumps(main(),allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(ok=False,accepted=False,error=type(exc).__name__,message=str(exc))))
        sys.exit(1)
