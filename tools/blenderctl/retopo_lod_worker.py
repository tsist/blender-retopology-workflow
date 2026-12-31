"""Blender subprocess used only by the versioned offline adapters."""
import json, os, subprocess
from retopo_cli import KIT, FLAGS


def worker(binary, folder, timeout, script, argv, *, project=None, marker=None):
    # from_pydata edge ordering can change with thread count. Match the default desktop host.
    threads = []
    cmd = [binary, "-b", *FLAGS, *threads, "--python-exit-code", "1"]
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
