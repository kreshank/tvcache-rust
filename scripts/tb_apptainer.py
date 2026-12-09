"""Apptainer backend for Terminal-Bench capture on clusters without Docker.

Images: each task Dockerfile is replayed into a user-owned sandbox directory (FROM pulled with
`apptainer build --sandbox`; WORKDIR/ENV/ARG/COPY/RUN applied in order). RUN steps execute as the
calling user (cluster policy: unprivileged only, no fakeroot), so tasks that install system packages
cannot be built here; build those with docker elsewhere and use tb_fetch_images.py. Rollouts: the task sandbox is copied (the fork), started as a writable Apptainer
instance, and driven by terminal-bench's own TmuxSession through a docker-like exec_run shim.
"""
from collections import namedtuple
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import uuid

APPTAINER = os.environ.get("APPTAINER_BIN", "/share/apps/software/apptainer/apptainer-1.4.5/bin/apptainer")
ExecResult = namedtuple("ExecResult", "exit_code output")
META = ".tcg-image.json"


def parse_dockerfile(text):
    """Return [(INSTRUCTION, argument)] handling comments, continuations and RUN heredocs."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        while line.rstrip().endswith("\\") and i < len(lines):
            nxt = lines[i]
            i += 1
            if nxt.lstrip().startswith("#"):
                continue
            line = line.rstrip()[:-1] + " " + nxt.lstrip()
        word, _, arg = line.strip().partition(" ")
        heredoc = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", arg)
        if word.upper() == "RUN" and heredoc:
            body = []
            while i < len(lines) and lines[i].strip() != heredoc.group(1):
                body.append(lines[i])
                i += 1
            i += 1
            arg = arg + "\n" + "\n".join(body) + "\n" + heredoc.group(1)
        out.append((word.upper(), arg.strip()))
    return out


def rmtree(path):
    """rm -rf that also removes read-only trees (uv/pip caches)."""
    if Path(path).exists():
        subprocess.run(["chmod", "-R", "u+w", str(path)], capture_output=True)
        shutil.rmtree(path, ignore_errors=True)


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def base_sandbox(image, cache_dir):
    """Pull a Docker image once into a sandbox directory; returns its path."""
    path = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", image)
    if not (path / "bin").exists():
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        rmtree(tmp)
        res = _run([APPTAINER, "build", "--sandbox", "--force", str(tmp), f"docker://{image}"])
        if res.returncode:
            raise RuntimeError(f"pull {image} failed: {res.stderr[-800:]}")
        try:
            tmp.rename(path)
        except OSError:  # another build pulled the same image first
            rmtree(tmp)
    return path


def _exec_args(rootfs, workdir, env):
    (Path(rootfs) / "tmp").mkdir(exist_ok=True)
    args = [APPTAINER, "exec", "--writable", "--containall", "--no-home", "--pwd", workdir,
            "--bind", f"{rootfs}/tmp:/tmp"]
    for key, value in env.items():
        args += ["--env", f"{key}={value}"]
    return args + [str(rootfs)]


def build_image(task_dir, images_dir, cache_dir, log=print):
    """Replay task_dir/Dockerfile into images_dir/<task>; returns (ok, info)."""
    task_dir, target = Path(task_dir), Path(images_dir) / Path(task_dir).name
    if (target / META).exists():
        return True, json.loads((target / META).read_text())
    steps = parse_dockerfile((task_dir / "Dockerfile").read_text())
    started = time.monotonic()
    workdir, env, args = "/", {"PIP_DEFAULT_TIMEOUT": "120", "PIP_RETRIES": "10"}, {}
    froms = 0
    tmp = target.with_name(target.name + ".building")
    rmtree(tmp)
    try:
        for instr, arg in steps:
            if instr == "FROM":
                froms += 1
                if froms > 1:
                    raise RuntimeError("multi-stage Dockerfile not supported")
                image = [w for w in arg.split() if not w.startswith("--")][0]
                rmtree(tmp)
                shutil.copytree(base_sandbox(image, cache_dir), tmp, symlinks=True)
                meta_path = tmp / ".singularity.d" / "env" / "10-docker2singularity.sh"
                if meta_path.exists():  # inherit image ENV (e.g. PATH for python images)
                    for m in re.finditer(r'export (\w+)="?(.*?)"?$', meta_path.read_text(), re.M):
                        if m.group(1) not in ("HOME", "USER"):
                            env.setdefault(m.group(1), m.group(2))
            elif instr == "WORKDIR":
                workdir = arg if arg.startswith("/") else str(Path(workdir) / arg)
                (tmp / workdir.lstrip("/")).mkdir(parents=True, exist_ok=True)
            elif instr in ("ENV", "ARG"):
                pairs = re.findall(r'(\w+)=("[^"]*"|\S+)', arg) or ([tuple(arg.split(None, 1))] if " " in arg else [])
                for key, value in pairs:
                    (env if instr == "ENV" else args)[key] = value.strip('"')
            elif instr in ("COPY", "ADD"):
                words = shlex.split(arg)
                origin = next((w.split("=", 1)[1] for w in words if w.startswith("--from=")), None)
                parts = [w for w in words if not w.startswith("--")]
                *sources, dest = parts
                dest_abs = dest if dest.startswith("/") else str(Path(workdir) / dest)
                context = base_sandbox(origin, cache_dir) if origin else task_dir
                if origin and ":" not in origin and "/" not in origin:
                    raise RuntimeError(f"COPY --from stage {origin!r} not supported")
                for source in sources:
                    source = source.lstrip("/") if origin else source
                    if source in (".", "./"):
                        matches = [context]
                    else:
                        matches = sorted(context.glob(source)) or [context / source]
                    for src in matches:
                        into = tmp / dest_abs.lstrip("/")
                        if src.is_dir():  # docker copies directory contents, not the directory
                            shutil.copytree(src, into, symlinks=True, dirs_exist_ok=True)
                        else:
                            if dest.endswith("/") or into.is_dir() or len(sources) > 1:
                                into.mkdir(parents=True, exist_ok=True)
                                into = into / src.name
                            into.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, into)
            elif instr == "RUN":
                command = arg
                if command.startswith("["):
                    command = " ".join(shlex.quote(c) for c in json.loads(command))
                res = _run(_exec_args(tmp, workdir, {**args, **env})
                           + ["/bin/sh", "-c", f"export HOME=/root; {command}"])
                if res.returncode:
                    raise RuntimeError(f"RUN failed ({res.returncode}): {command[:200]!r}: "
                                       f"{(res.stderr or res.stdout)[-600:]}")
            # USER, CMD, ENTRYPOINT, EXPOSE, VOLUME, LABEL: no effect on the agent sandbox here.
        (tmp / "logs").mkdir(exist_ok=True)
        info = dict(task=task_dir.name, workdir=workdir, env=env, build_s=time.monotonic() - started,
                    built_with="dockerfile replay (unprivileged)",
                    bytes=sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file() and not f.is_symlink()))
        (tmp / META).write_text(json.dumps(info))
        rmtree(target)
        tmp.rename(target)
        return True, info
    except Exception as exc:
        rmtree(tmp)
        return False, dict(task=task_dir.name, error=str(exc)[:1200], build_s=time.monotonic() - started)


class ApptainerContainer:
    """The slice of docker's Container API that TmuxSession uses."""

    def __init__(self, instance, workdir, env):
        self.instance, self.workdir = instance, workdir
        self.env = {k: v for k, v in env.items() if k not in ("HOME", "USER")}

    def exec_run(self, cmd, user=None, **_):
        args = [APPTAINER, "exec", "--pwd", self.workdir]
        for key, value in self.env.items():
            args += ["--env", f"{key}={value}"]
        res = subprocess.run(args + [f"instance://{self.instance}", "env", "HOME=/root", *cmd], capture_output=True)
        return ExecResult(res.returncode, res.stdout + res.stderr)


class ApptainerTerminal:
    """Fork a task image, run it as an instance, and hand out terminal-bench TmuxSessions."""

    def __init__(self, image_dir, work_root):
        self.image_dir = Path(image_dir)
        self.meta = json.loads((self.image_dir / META).read_text())
        self.instance = f"tcg-{uuid.uuid4().hex[:12]}"
        self.rootfs = Path(work_root) / self.instance
        self.container = None
        self.fork_s = None

    def start(self):
        started = time.monotonic()
        # copy-on-write clone where the filesystem supports it (XFS/btrfs), plain copy otherwise
        res = _run(["cp", "-a", "--reflink=auto", str(self.image_dir), str(self.rootfs)])
        if res.returncode:
            raise RuntimeError(f"fork copy failed: {res.stderr[-400:]}")
        self.fork_s = time.monotonic() - started
        # cp -a gives every copied inode a fresh ctime, so files with ctime after this marker are
        # exactly the ones written since the fork (ctime cannot be forged by tar -x, pip, touch -d).
        self.marker = self.rootfs.parent / f"{self.instance}.forked"
        self.marker.touch()
        self.snapshots = 0
        (self.rootfs / "tmp").mkdir(exist_ok=True)
        # tmux cannot create its socket dir under this bind mount itself; pre-create it.
        (self.rootfs / "tmp" / f"tmux-{os.getuid()}").mkdir(mode=0o700, exist_ok=True)
        args = [APPTAINER, "instance", "start", "--writable", "--containall", "--no-home",
                "--bind", f"{self.rootfs}/tmp:/tmp"]
        for key, value in self.meta["env"].items():
            args += ["--env", f"{key}={value}"]
        res = _run(args + [str(self.rootfs), self.instance])
        if res.returncode:
            raise RuntimeError(f"instance start failed: {res.stderr[-600:]}")
        # docker's root prompt (the paper's prompt shows root@<host>:/app#); PROMPT_COMMAND re-applies
        # it after .bashrc, which would otherwise print "I have no name!@<node>" for our uid.
        prompt = f"root@{self.instance[-12:]}:\\w# "
        env = {**self.meta["env"], "PS1": prompt, "PROMPT_COMMAND": f"PS1='{prompt}'"}
        self.container = ApptainerContainer(self.instance, self.meta["workdir"], env)

    def create_session(self, name, **_):
        from terminal_bench.terminal.tmux_session import TmuxSession

        rootfs = self.rootfs

        class Session(TmuxSession):
            def copy_to_container(self, paths, container_dir=None, container_filename=None):
                for path in [paths] if isinstance(paths, Path) else paths:
                    into = rootfs / (container_dir or "/").lstrip("/")
                    into.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, into / (container_filename or Path(path).name))

        session = Session(session_name=name, container=self.container, disable_recording=True)
        session.start()
        return session

    def changed_bytes(self):
        """Bytes added or modified relative to the image (proxy for a snapshot's size)."""
        total = 0
        for path in self.rootfs.rglob("*"):
            if path.is_file() and not path.is_symlink():
                base = self.image_dir / path.relative_to(self.rootfs)
                try:
                    st = path.stat()
                    if not base.exists() or base.stat().st_mtime_ns != st.st_mtime_ns or base.stat().st_size != st.st_size:
                        total += st.st_size
                except OSError:
                    continue
        return total

    def snapshot(self):
        """Measure a restorable snapshot of the current sandbox state.

        bytes/files: regular files written since the fork (the diff layer a snapshot must store;
        deletions and directories are not counted). clone_s: time to materialise the snapshot as a
        copy-on-write clone of the whole sandbox, the same operation a restore (fork) performs.
        The clone is deleted right away; only its cost is kept.
        """
        import threading

        started = time.monotonic()
        res = _run(["find", str(self.rootfs), "-xdev", "-type", "f", "-cnewer", str(self.marker),
                    "-printf", "%s\n"])
        sizes = [int(x) for x in res.stdout.split()]
        scanned = time.monotonic()
        self.snapshots += 1
        target = self.rootfs.parent / f"{self.instance}.snap{self.snapshots}"
        clone = _run(["cp", "-a", "--reflink=auto", str(self.rootfs), str(target)])
        cloned = time.monotonic()
        threading.Thread(target=rmtree, args=(target,), daemon=False).start()
        snap = dict(bytes=sum(sizes), files=len(sizes), scan_s=scanned - started, clone_s=cloned - scanned)
        if clone.returncode:
            snap["clone_error"] = clone.stderr[-300:]
        return snap

    def stop(self):
        _run([APPTAINER, "instance", "stop", self.instance])
        if getattr(self, "marker", None):
            self.marker.unlink(missing_ok=True)
        # delete the fork in the background so cleanup does not extend the rollout
        import threading
        threading.Thread(target=rmtree, args=(self.rootfs,), daemon=False).start()


def main():
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description="Build Terminal-Bench task sandboxes for Apptainer")
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--difficulty", action="append", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.images.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    tasks = []
    for task_yaml in sorted(args.tasks_dir.glob("*/task.yaml")):
        task = task_yaml.parent
        level = re.search(r"^difficulty:\s*(\w+)", task_yaml.read_text(), re.M)
        if not level or level.group(1) not in args.difficulty:
            continue
        compose = (task / "docker-compose.yaml").read_text() if (task / "docker-compose.yaml").exists() else ""
        services = re.findall(r"^  [A-Za-z0-9_-]+:\s*$", compose.split("services:")[-1], re.M)
        reason = None
        if not (task / "Dockerfile").exists():
            reason = "no Dockerfile (prebuilt image)"
        elif len(services) > 1:
            reason = "multi-container compose"
        elif re.search(r"apt-get|apt |apk add|dpkg", (task / "Dockerfile").read_text()):
            reason = "needs root (system packages)"
        tasks.append((task, level.group(1), reason))
    buildable = [t for t in tasks if t[2] is None]
    for task, _, _ in buildable:  # pull base images serially to avoid racing on the cache
        for instr, arg in parse_dockerfile((task / "Dockerfile").read_text()):
            if instr == "FROM":
                try:
                    base_sandbox([w for w in arg.split() if not w.startswith("--")][0], args.cache)
                except Exception:
                    pass
    with ThreadPoolExecutor(args.threads) as pool:
        built = dict(zip([t[0].name for t in buildable], pool.map(
            lambda t: build_image(t[0], args.images, args.cache), buildable)))
    report = {}
    for task, level, reason in tasks:
        if reason:
            report[task.name] = dict(difficulty=level, ok=False, skipped=reason)
        else:
            ok, info = built[task.name]
            report[task.name] = dict(difficulty=level, ok=ok, **info)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    for level in args.difficulty:
        rows = [r for r in report.values() if r["difficulty"] == level]
        print(f"{level}: {sum(r['ok'] for r in rows)}/{len(rows)} built", flush=True)


if __name__ == "__main__":
    main()
