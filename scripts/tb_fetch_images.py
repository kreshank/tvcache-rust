"""Fetch Terminal-Bench task images built on GitHub Actions and prepare unprivileged Apptainer sandboxes.

fetch:   download `<task>.tar.zst.part*` assets of the tb-images release (private repo, read-only
         token), verify sha256, and convert each `docker save` archive once into
         <sif_dir>/<task>.sif plus <task>.json (WorkingDir/Env/User from the image config).
prepare: unpack SIFs into writable, user-owned sandboxes on node-local disk for tb_rollouts.py
         (--images-dir). Everything runs as the calling user (cluster policy: no fakeroot).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import time
import urllib.request

from tb_apptainer import APPTAINER, META, rmtree

API = "https://api.github.com/repos/{repo}/releases/tags/{tag}"


def gh(url, token, accept="application/vnd.github+json"):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": accept,
                                                   "X-GitHub-Api-Version": "2022-11-28"})
    return urllib.request.urlopen(request, timeout=600)


def list_assets(repo, tag, token):
    release = json.load(gh(API.format(repo=repo, tag=tag), token))
    assets = {}
    page, url = 1, release["assets_url"]
    while True:
        batch = json.load(gh(f"{url}?per_page=100&page={page}", token))
        if not batch:
            return assets
        assets.update({a["name"]: a for a in batch})
        page += 1


def download(asset, token, dest):
    with gh(asset["url"], token, accept="application/octet-stream") as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out, 16 << 20)


def image_config(archive):
    """WorkingDir/Env/User from a `docker save` tar (manifest.json -> config blob)."""
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
        config = json.load(tar.extractfile(manifest[0]["Config"]))["config"]
    env = dict(item.split("=", 1) for item in config.get("Env") or [] if "=" in item)
    return dict(workdir=config.get("WorkingDir") or "/", user=config.get("User") or "",
                env={k: v for k, v in env.items() if k not in ("HOME", "USER")})


def fetch_one(task, assets, token, sif_dir, work):
    sif, meta = sif_dir / f"{task}.sif", sif_dir / f"{task}.json"
    if sif.exists() and meta.exists():
        return task, "cached"
    parts = sorted(n for n in assets if n.startswith(f"{task}.tar.zst.part"))
    sums = {}
    tmp = work / task
    rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        download(assets[f"{task}.sha256"], token, tmp / "sha256")
        sums = dict(reversed(line.split()) for line in (tmp / "sha256").read_text().splitlines())
        for name in parts:
            download(assets[name], token, tmp / name)
            digest = hashlib.sha256((tmp / name).read_bytes()).hexdigest()
            if digest != sums.get(name):
                raise RuntimeError(f"checksum mismatch for {name}")
        archive = tmp / f"{task}.tar"
        with open(archive, "wb") as out:
            cat = subprocess.Popen(["cat", *[str(tmp / n) for n in parts]], stdout=subprocess.PIPE)
            subprocess.run(["zstd", "-d", "-q", "-c"], stdin=cat.stdout, stdout=out, check=True)
            cat.wait()
        info = image_config(archive)
        started = time.monotonic()
        # --disable-cache: concurrent builds sharing ~/.apptainer/cache race on blobs
        # ("image ... not found in layout"); the archive is local anyway.
        res = subprocess.run([APPTAINER, "build", "--force", "--disable-cache", str(sif.with_suffix(".sif.tmp")),
                              f"docker-archive://{archive}"], capture_output=True, text=True,
                             env={**os.environ, "APPTAINER_TMPDIR": str(tmp)})
        if res.returncode:
            raise RuntimeError(f"apptainer build failed: {res.stderr[-600:]}")
        sif.with_suffix(".sif.tmp").rename(sif)
        meta.write_text(json.dumps(dict(task=task, built_with="docker compose build (GitHub Actions)",
                                        sif_build_s=time.monotonic() - started, **info), indent=1))
        return task, "ok"
    except Exception as exc:
        return task, f"FAILED: {str(exc)[:300]}"
    finally:
        rmtree(tmp)


# The agent runs as the calling user (no fakeroot), so dpkg would refuse every `apt-get install`
# the agent types ("requires superuser privilege"); in Docker it is root and they succeed. dpkg's
# own force-not-root option lets them install (some maintainer scripts needing real root still
# report errors). Plain config file, no privileges.
DPKG_NOT_ROOT = "etc/dpkg/dpkg.cfg.d/zz-tcg-force-not-root"


def prepare_one(task, sif_dir, images):
    target = images / task
    if (target / META).exists() and json.loads((target / META).read_text()).get("owner_access"):
        return task, "cached"
    info = json.loads((sif_dir / f"{task}.json").read_text())
    tmp = images / f"{task}.building"
    rmtree(tmp)
    res = subprocess.run([APPTAINER, "build", "--sandbox", "--force", str(tmp), str(sif_dir / f"{task}.sif")],
                         capture_output=True, text=True)
    if res.returncode:
        rmtree(tmp)
        return task, f"FAILED: {res.stderr[-300:]}"
    # Docker's root ignores mode bits; the unprivileged agent does not. Give the owner (us) the
    # access root would have, e.g. to read-only caches built into some images (u+rwX: dirs and
    # already-executable files get x, nothing else does).
    _ = subprocess.run(["chmod", "-R", "u+rwX", str(tmp)], capture_output=True)
    (tmp / "logs").mkdir(exist_ok=True)
    dpkg = (tmp / "etc/dpkg").is_dir()
    if dpkg:
        (tmp / DPKG_NOT_ROOT).parent.mkdir(parents=True, exist_ok=True)
        (tmp / DPKG_NOT_ROOT).write_text("# TVCache capture: let the unprivileged agent install packages\nforce-not-root\n")
    (tmp / info["workdir"].lstrip("/")).mkdir(parents=True, exist_ok=True)
    size = 0
    for root, _dirs, files in os.walk(tmp, onerror=lambda _e: None):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            size += st.st_size if stat.S_ISREG(st.st_mode) else 0
    (tmp / META).write_text(json.dumps(dict(task=task, workdir=info["workdir"], env=info["env"],
                                            image_user=info["user"], built_with=info["built_with"], bytes=size,
                                            dpkg_force_not_root=dpkg, owner_access="chmod -R u+rwX")))
    rmtree(target)
    tmp.rename(target)
    return task, "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--repo", default="liu-bodong/tb-images")
    f.add_argument("--tag", default="tb-d28711d")
    f.add_argument("--token-file", type=Path, default=Path.home() / ".config/tvcache/gh-tb-images.token")
    f.add_argument("--sif-dir", type=Path, required=True)
    f.add_argument("--work", type=Path, required=True, help="local scratch for archives")
    f.add_argument("--threads", type=int, default=4)
    p = sub.add_parser("prepare")
    p.add_argument("--sif-dir", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.cmd == "fetch":
        token = args.token_file.read_text().strip()
        assets = list_assets(args.repo, args.tag, token)
        tasks = sorted(n[:-len(".done")] for n in assets if n.endswith(".done"))
        args.sif_dir.mkdir(parents=True, exist_ok=True)
        print(f"{len(tasks)} finished task images in release {args.tag}", flush=True)
        with ThreadPoolExecutor(args.threads) as pool:
            for task, status in pool.map(lambda t: fetch_one(t, assets, token, args.sif_dir, args.work), tasks):
                print(f"{task}: {status}", flush=True)
    else:
        args.images.mkdir(parents=True, exist_ok=True)
        tasks = sorted(p.stem for p in args.sif_dir.glob("*.sif"))
        with ThreadPoolExecutor(args.threads) as pool:
            results = list(pool.map(lambda t: prepare_one(t, args.sif_dir, args.images), tasks))
        bad = [r for r in results if r[1].startswith("FAILED")]
        print(f"prepared {len(results) - len(bad)}/{len(results)} sandboxes", flush=True)
        for task, status in bad:
            print(f"{task}: {status}", flush=True)


if __name__ == "__main__":
    main()
