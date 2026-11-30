"""Publish single-GPU recovery checkpoints and reports only after their writes finish."""

import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


def checkpoint_dir(adapter):
    return adapter.with_name(adapter.name + "-checkpoints")


def checkpoints(adapter):
    root = checkpoint_dir(adapter)
    if not root.exists():
        return []
    paths = []
    for path in root.iterdir():
        match = re.fullmatch(r"checkpoint-([1-9]\d*)", path.name)
        if not match or path.is_symlink() or not (path / "recovery.json").is_file():
            raise ValueError(f"Unexpected entry in recovery checkpoint directory: {path}")
        paths.append((int(match[1]), path))
    return [path for _, path in sorted(paths)]


def checkpoint_step(path):
    for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                 "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise ValueError(f"Incomplete Trainer checkpoint: {path / name}")
    step = json.loads((path / "trainer_state.json").read_text())["global_step"]
    if not isinstance(step, int) or step <= 0 or path.name != f"checkpoint-{step}":
        raise ValueError(f"Invalid Trainer step {step} in {path}")
    return step


def publish_checkpoint(staging, adapter, metadata):
    checkpoint_step(staging)
    root = checkpoint_dir(adapter)
    root.mkdir(exist_ok=True)
    previous = checkpoints(adapter)
    dest = root / staging.name
    if dest.exists():
        raise FileExistsError(dest)
    (staging / "recovery.json").write_text(json.dumps(metadata, indent=2))
    staging.rename(dest)  # staging and destination are on the same artifact mount
    for old in previous[:-1]:
        retired = staging.parent / f"retired-{old.name}"
        old.rename(retired)
        shutil.rmtree(retired)
    return dest


def publish_json(path, data):
    """Same-filesystem, exclusive publication; a killed writer cannot expose partial JSON."""
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.link(tmp, path)
