"""Populate ignored assets from pinned upstream versions. No GitHub token required."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, shutil, tarfile, tempfile, time, urllib.request

ROOT = Path(__file__).resolve().parent
FILES = json.loads((ROOT / "assets.sha256.json").read_text())
ROBOT = "https://raw.githubusercontent.com/Zolkin1/robot_rl/3c280e185e801060e6a73e77fa4ab2b650372ebb/"
WM = "https://raw.githubusercontent.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/c099d7dc2d7a5df5850ba53e1e4992dc40409685/"
HF = ("https://huggingface.co/zolkin/robot_rl/resolve/33a13e05479f0a98389a44faa2b4e6296eafb66e/"
      "running_clf_sym/2026-02-27_11-09-13_T1_running_ABL_CLF_GOAL_ADJ_DYNAMIC_HD_ALL_more_torque_pen_more_goal_sym/")
ARCHIVE = "https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/download/v1.0/e13i_0291000.tar.gz"
ARCHIVE_SHA = "2aa3f4ca81d7a2e4cdf357d9a3b60d6809fd7d87e0db3005cad55d3ef22709fa"
CKPT = ROOT / "e13i_0291000" / "ckpt_e13i_0291000.pt"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, target, expected):
    if target.is_file():
        if digest(target) == expected:
            return
        raise ValueError(f"Existing file has different content: {target}. Move it aside to retry.")
    target.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dst:
                tmp = Path(dst.name)
                with urllib.request.urlopen(url, timeout=90) as src:
                    shutil.copyfileobj(src, dst)
            if digest(tmp) != expected:
                raise ValueError(f"SHA-256 mismatch for {target.name}")
            tmp.replace(target)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


def asset(name):
    if name.startswith("robot_rl-main/"):
        url = ROBOT + name.split("/", 1)[1]
    elif name.startswith("SuperMimic-Repro-Sim2Real-main/"):
        url = WM + name.split("/", 1)[1]
    else:
        url = HF + name
    fetch(url, ROOT / name, FILES[name])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, help="Local copy of the upstream e13i_0291000.tar.gz")
    ap.add_argument("--files-only", action="store_true")
    args = ap.parse_args()
    with ThreadPoolExecutor(max_workers=5) as workers:
        list(workers.map(asset, FILES))
    print(f"Verified {len(FILES)} upstream files.")
    if args.files_only:
        return
    archive = args.archive or ROOT / ".cache" / "e13i_0291000.tar.gz"
    if not args.archive:
        fetch(ARCHIVE, archive, ARCHIVE_SHA)
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected release archive")
    with tarfile.open(archive, "r:gz") as tf:
        found = [m for m in tf if m.isfile() and Path(m.name).name == CKPT.name]
        if len(found) != 1:
            raise ValueError("Expected one dynamics checkpoint")
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        with tf.extractfile(found[0]) as src, tempfile.TemporaryDirectory(dir=CKPT.parent) as temp:
            stage = Path(temp) / CKPT.name
            with stage.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if CKPT.exists() and digest(CKPT) != digest(stage):
                raise ValueError(f"Preserving existing checkpoint: {CKPT}")
            if not CKPT.exists():
                stage.replace(CKPT)
    print("Dynamics checkpoint verified.")


if __name__ == "__main__":
    main()
