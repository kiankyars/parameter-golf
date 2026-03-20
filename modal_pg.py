from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import modal

APP_NAME = "parameter-golf"
PYTHON_VERSION = "3.11"
REPO_DIR = Path("/root/parameter-golf")
REMOTE_PGDATA_ROOT = Path("/mnt/pgdata")
REMOTE_RESULTS_ROOT = Path("/mnt/results")
RESULTS_RUNS_ROOT = REMOTE_RESULTS_ROOT / "runs"
LOCAL_FETCH_ROOT = Path(".modal_runs")
DATA_VOLUME_NAME = "parameter-golf-data-sp1024"
RESULTS_VOLUME_NAME = "parameter-golf-results"
EPHEMERAL_DISK_MIB = 524288
RECORD_TRACK = "record-10min-16mb"
NON_RECORD_TRACK = "non-record-unlimited-compute-16mb"
DEFAULT_VARIANT = "sp1024"
DEFAULT_TRAIN_SHARDS = 80
DEFAULT_RECORD_NAME = "Modal 8xH100 Record Attempt"
DEFAULT_NON_RECORD_NAME = "Modal 8xH100 Shakeout"
DEFAULT_AUTHOR = "Kian Kyars"
DEFAULT_GITHUB_ID = "kiankyars"
DEFAULT_TRAINER_PATH = "train_gpt.py"

DATA_VOLUME = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
RESULTS_VOLUME = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
APP = modal.App(APP_NAME)

IMAGE = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install_from_requirements("requirements.txt")
    .pip_install("zstandard")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(
        ".",
        remote_path=str(REPO_DIR),
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            ".mypy_cache",
            ".modal_runs",
            "logs",
            "data/datasets",
            "data/tokenizers",
            "data/manifest.json",
            "data/docs_selected.jsonl",
        ],
    )
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(ts: datetime | None = None) -> str:
    if ts is None:
        ts = _utc_now()
    return ts.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "run"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_output(args: list[str]) -> str:
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    return proc.stdout.strip()


def _default_author() -> str:
    return _git_output(["git", "config", "user.name"]) or DEFAULT_AUTHOR


def _default_github_id() -> str:
    remote = _git_output(["git", "remote", "get-url", "origin"])
    match = re.search(r"[:/]([^/]+)/parameter-golf(?:\.git)?$", remote)
    return match.group(1) if match else DEFAULT_GITHUB_ID


def _git_commit() -> str:
    return _git_output(["git", "rev-parse", "HEAD"]) or "unknown"


def _git_dirty() -> bool:
    return bool(_git_output(["git", "status", "--short"]))


def _parse_extra_env(extra_env: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not extra_env.strip():
        return out
    for item in extra_env.split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Invalid extra_env item {item!r}; expected KEY=VALUE")
        out[key.strip()] = value
    return out


def _variant_paths(variant: str) -> tuple[str, str]:
    if variant.startswith("sp") and variant[2:].isdigit():
        vocab_size = int(variant[2:])
        return f"fineweb10B_{variant}", f"fineweb_{vocab_size}_bpe.model"
    raise ValueError(f"Unsupported variant {variant!r}; this workflow currently supports SentencePiece variants only")


def _data_state(variant: str) -> dict[str, Any]:
    dataset_dir_name, tokenizer_filename = _variant_paths(variant)
    dataset_dir = REMOTE_PGDATA_ROOT / "datasets" / dataset_dir_name
    train_files = sorted(dataset_dir.glob("fineweb_train_*.bin"))
    val_files = sorted(dataset_dir.glob("fineweb_val_*.bin"))
    tokenizer_path = REMOTE_PGDATA_ROOT / "tokenizers" / tokenizer_filename
    manifest_path = REMOTE_PGDATA_ROOT / "manifest.json"
    return {
        "variant": variant,
        "dataset_dir_name": dataset_dir_name,
        "dataset_dir": str(dataset_dir),
        "tokenizer_path": str(tokenizer_path),
        "train_shards_local": len(train_files),
        "val_shards_local": len(val_files),
        "tokenizer_exists": tokenizer_path.is_file(),
        "manifest_exists": manifest_path.is_file(),
    }


def _ensure_symlink(link_path: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve(strict=False) == target:
            return
        link_path.unlink()
    elif link_path.exists():
        if link_path.is_dir():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target, target_is_directory=target.suffix == "")


def _prepare_repo_data_links() -> None:
    _ensure_symlink(REPO_DIR / "data" / "datasets", REMOTE_PGDATA_ROOT / "datasets")
    _ensure_symlink(REPO_DIR / "data" / "tokenizers", REMOTE_PGDATA_ROOT / "tokenizers")
    _ensure_symlink(REPO_DIR / "data" / "manifest.json", REMOTE_PGDATA_ROOT / "manifest.json")
    _ensure_symlink(REPO_DIR / "data" / "docs_selected.jsonl", REMOTE_PGDATA_ROOT / "docs_selected.jsonl")
    _ensure_symlink(
        REPO_DIR / "data" / "docs_selected.source_manifest.json",
        REMOTE_PGDATA_ROOT / "docs_selected.source_manifest.json",
    )


def _ensure_repo_import_path() -> None:
    repo_path = str(REPO_DIR)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_command_tee(command: list[str], *, cwd: Path, env: dict[str, str], tee_path: Path) -> int:
    tee_path.parent.mkdir(parents=True, exist_ok=True)
    with tee_path.open("w", encoding="utf-8") as tee:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            tee.write(line)
        return process.wait()


def _gpu_inventory() -> tuple[list[str], str]:
    proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    output = (proc.stdout or "") + (proc.stderr or "")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    gpu_lines = [line for line in lines if line.startswith("GPU ")]
    return gpu_lines, output


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _parse_train_log(log_text: str) -> dict[str, Any]:
    val_matches = list(
        re.finditer(
            r"step:(\d+)/(\d+)\s+val_loss:(\d+\.\d+)\s+val_bpb:(\d+\.\d+)\s+train_time:(\d+)ms",
            log_text,
        )
    )
    final_exact_matches = list(
        re.finditer(r"(final_[^\s]+_exact)\s+val_loss:(\d+\.\d+)\s+val_bpb:(\d+\.\d+)", log_text)
    )
    total_submission_matches = list(
        re.finditer(r"Total submission size ([^:]+):\s+(\d+)\s+bytes", log_text)
    )
    bytes_model_matches = list(
        re.finditer(r"Serialized model ([^:]+):\s+(\d+)\s+bytes", log_text)
    )
    bytes_code = re.search(r"Code size:\s+(\d+)\s+bytes", log_text)
    bytes_raw = re.search(r"Serialized model:\s+(\d+)\s+bytes", log_text)
    step_stop = re.search(r"stopping_early: wallclock_cap train_time:(\d+)ms step:(\d+)/(\d+)", log_text)
    peak_mem = re.search(r"peak memory allocated:\s+(\d+)\s+MiB reserved:\s+(\d+)\s+MiB", log_text)

    parsed: dict[str, Any] = {}
    if val_matches:
        last_val = val_matches[-1]
        parsed["pre_quant_val_loss"] = float(last_val.group(3))
        parsed["pre_quant_val_bpb"] = float(last_val.group(4))
        parsed["step_stop"] = int(last_val.group(1))
        parsed["iterations"] = int(last_val.group(2))
        parsed["wallclock_seconds"] = int(last_val.group(5)) / 1000.0
    if final_exact_matches:
        chosen = next(
            (m for m in reversed(final_exact_matches) if "sliding_window" in m.group(1)),
            final_exact_matches[-1],
        )
        parsed["final_metric_name"] = chosen.group(1)
        parsed["val_loss"] = float(chosen.group(2))
        parsed["val_bpb"] = float(chosen.group(3))
    if total_submission_matches:
        last_total = total_submission_matches[-1]
        parsed["submission_format"] = last_total.group(1)
        parsed["bytes_total"] = int(last_total.group(2))
    if bytes_model_matches:
        last_model = bytes_model_matches[-1]
        parsed["model_format"] = last_model.group(1)
        parsed["bytes_model_artifact"] = int(last_model.group(2))
    if bytes_code:
        parsed["bytes_code"] = int(bytes_code.group(1))
    if bytes_raw:
        parsed["bytes_model_raw"] = int(bytes_raw.group(1))
    if step_stop:
        parsed["wallclock_seconds"] = int(step_stop.group(1)) / 1000.0
        parsed["step_stop"] = int(step_stop.group(2))
        parsed["iterations"] = int(step_stop.group(3))
    if peak_mem:
        parsed["peak_memory_allocated_mib"] = int(peak_mem.group(1))
        parsed["peak_memory_reserved_mib"] = int(peak_mem.group(2))
    return parsed


def _stage_variant_into_volume(variant: str, train_shards: int) -> None:
    _ensure_repo_import_path()
    cached = importlib.import_module("data.cached_challenge_fineweb")
    cached.ROOT = REMOTE_PGDATA_ROOT
    cached.DATASETS_DIR = REMOTE_PGDATA_ROOT / "datasets"
    cached.TOKENIZERS_DIR = REMOTE_PGDATA_ROOT / "tokenizers"

    dataset_dir = cached.dataset_dir_for_variant(variant)
    manifest = cached.load_manifest(skip_manifest_download=False)
    dataset_entry = next((x for x in manifest.get("datasets", []) if x.get("name") == dataset_dir), None)
    if dataset_entry is None:
        raise ValueError(f"dataset {dataset_dir} not found in manifest")
    max_train_shards = int((dataset_entry.get("stats") or {}).get("files_train"))
    val_shards = int((dataset_entry.get("stats") or {}).get("files_val"))
    if train_shards > max_train_shards:
        raise ValueError(f"{variant} only has {max_train_shards} training shards, requested {train_shards}")
    tokenizer_name = dataset_entry.get("tokenizer_name")
    tokenizer_entry = next((x for x in manifest.get("tokenizers", []) if x.get("name") == tokenizer_name), None)
    if tokenizer_entry is None:
        raise ValueError(f"tokenizer {tokenizer_name} not found in manifest")

    dataset_prefix = f"{cached.REMOTE_ROOT_PREFIX}/datasets/{dataset_dir}"
    for i in range(val_shards):
        cached.get(f"{dataset_prefix}/fineweb_val_{i:06d}.bin")
    for i in range(train_shards):
        cached.get(f"{dataset_prefix}/fineweb_train_{i:06d}.bin")
    for artifact_path in cached.artifact_paths_for_tokenizer(tokenizer_entry):
        cached.get(f"{cached.REMOTE_ROOT_PREFIX}/{artifact_path}")


def _blurb_from_manifest(manifest: dict[str, Any]) -> str:
    variant = manifest["variant"]
    submission_name = manifest["submission_name"]
    track = manifest["track"]
    trainer_source = manifest["trainer_source"]
    val_bpb = manifest.get("metrics", {}).get("val_bpb")
    wallclock = manifest["trainer_env"].get("MAX_WALLCLOCK_SECONDS")
    if track == RECORD_TRACK:
        return (
            f"{submission_name} on Modal 8xH100 using `{trainer_source}` "
            f"and the published {variant} export; score is the final logged exact metric "
            f"under the 16,000,000-byte cap."
        )
    score = f"{val_bpb:.4f}" if isinstance(val_bpb, (int, float)) else "unknown"
    return (
        f"Non-record submission: {submission_name} on Modal 8xH100 using `{trainer_source}` "
        f"and the published {variant} export; wallclock cap was {wallclock}s "
        f"and the final exact metric scored {score} under the 16,000,000-byte cap."
    )


def _build_submission_json(manifest: dict[str, Any]) -> dict[str, Any]:
    metrics = manifest.get("metrics", {})
    payload: dict[str, Any] = {
        "author": manifest["author"],
        "github_id": manifest["github_id"],
        "name": manifest["submission_name"],
        "blurb": _blurb_from_manifest(manifest),
        "date": manifest["start_time_utc"],
        "val_loss": metrics["val_loss"],
        "val_bpb": metrics["val_bpb"],
        "bytes_total": metrics["bytes_total"],
        "bytes_code": metrics["bytes_code"],
    }
    if manifest["track"] != RECORD_TRACK:
        payload["track"] = manifest["track"]
        if "pre_quant_val_loss" in metrics:
            payload["pre_quant_val_loss"] = metrics["pre_quant_val_loss"]
        if "pre_quant_val_bpb" in metrics:
            payload["pre_quant_val_bpb"] = metrics["pre_quant_val_bpb"]
        if "step_stop" in metrics:
            payload["step_stop"] = metrics["step_stop"]
        if "wallclock_seconds" in metrics:
            payload["wallclock_seconds"] = metrics["wallclock_seconds"]
        if "bytes_model_artifact" in metrics:
            payload["bytes_model_artifact"] = metrics["bytes_model_artifact"]
    return payload


def _command_block(command: list[str], env_map: dict[str, str]) -> str:
    lines = [f"{key}={value} \\" for key, value in env_map.items()]
    lines.append(" ".join(command))
    return "\n".join(lines)


def _build_submission_readme(manifest: dict[str, Any]) -> str:
    metrics = manifest["metrics"]
    env_map = manifest["trainer_env"]
    command = manifest["trainer_command"]
    train_shards = manifest["data_state"]["train_shards_local"]
    trainer_source = manifest["trainer_source"]
    final_metric_name = metrics.get("final_metric_name", "final_metric_exact")
    model_format = metrics.get("model_format", "serialized model artifact")
    submission_format = metrics.get("submission_format", "submission artifact")
    base = []
    if manifest["track"] == RECORD_TRACK:
        base.append(f"This record captures `{manifest['submission_name']}`.")
    else:
        base.append(f"This record captures a Modal-managed non-record submission for `{manifest['submission_name']}`.")
    base.append("")
    base.append("Trainer changes in this snapshot:")
    base.append(f"- exact trainer snapshot copied from `{trainer_source}`")
    base.append("- published FineWeb export downloaded into a persistent Modal Volume and mounted into the training job")
    base.append(f"- hardware: `8xH100` on Modal using single-node `torchrun --standalone --nproc_per_node=8`")
    base.append(f"- wallclock cap: `{env_map['MAX_WALLCLOCK_SECONDS']}` seconds")
    base.append("")
    base.append("Configuration:")
    base.append(
        f"- Layout: `VOCAB_SIZE={env_map['VOCAB_SIZE']} NUM_LAYERS={env_map.get('NUM_LAYERS', '9')} "
        f"MODEL_DIM={env_map.get('MODEL_DIM', '512')} NUM_HEADS={env_map.get('NUM_HEADS', '8')} "
        f"NUM_KV_HEADS={env_map.get('NUM_KV_HEADS', '4')} MLP_MULT={env_map.get('MLP_MULT', '2')}`"
    )
    base.append(f"- Tied output/input embeddings: `TIE_EMBEDDINGS={env_map.get('TIE_EMBEDDINGS', '1')}`")
    if "TIED_EMBED_LR" in env_map:
        base.append(f"- Tied embedding LR: `TIED_EMBED_LR={env_map['TIED_EMBED_LR']}`")
    base.append(
        f"- Batching: `TRAIN_BATCH_TOKENS={env_map['TRAIN_BATCH_TOKENS']} TRAIN_SEQ_LEN={env_map['TRAIN_SEQ_LEN']}`"
    )
    base.append(f"- Dataset shards staged in Modal Volume: `{train_shards}` train shards")
    base.append("")
    base.append("Command (track-relevant params):")
    base.append("```bash")
    base.append(_command_block(command, env_map))
    base.append("```")
    base.append("")
    base.append("Key metrics (from `train.log`):")
    if "step_stop" in metrics:
        base.append(f"- Timed training stopped at `{metrics['step_stop']}/{metrics.get('iterations', 'unknown')}` steps.")
    if "pre_quant_val_loss" in metrics and "pre_quant_val_bpb" in metrics:
        base.append(
            f"- Pre-quant eval at stop: `val_loss:{metrics['pre_quant_val_loss']:.4f}`, "
            f"`val_bpb:{metrics['pre_quant_val_bpb']:.4f}`"
        )
    base.append(f"- Post-quant roundtrip eval: `val_loss:{metrics['val_loss']:.4f}`, `val_bpb:{metrics['val_bpb']:.4f}`")
    base.append(f"- Exact printed metric: `{final_metric_name} val_bpb:{metrics['val_bpb']:.8f}`")
    if "wallclock_seconds" in metrics:
        base.append(f"- Train time: `{metrics['wallclock_seconds']:.3f}s`")
    if "peak_memory_allocated_mib" in metrics and "peak_memory_reserved_mib" in metrics:
        base.append(
            f"- Peak memory: `{metrics['peak_memory_allocated_mib']} MiB allocated`, "
            f"`{metrics['peak_memory_reserved_mib']} MiB reserved`"
        )
    if "bytes_model_artifact" in metrics:
        base.append(f"- Serialized model `{model_format}`: `{metrics['bytes_model_artifact']}` bytes")
    base.append(f"- Code size: `{metrics['bytes_code']}` bytes")
    base.append(f"- Total submission size `{submission_format}`: `{metrics['bytes_total']}` bytes")
    base.append("")
    base.append("Included files:")
    base.append("- `train_gpt.py` (exact code snapshot used for the run)")
    base.append("- `train.log` (exact training log)")
    base.append("- `submission.json` (leaderboard metadata)")
    return "\n".join(base) + "\n"


def _record_base_dir(track: str) -> Path:
    if track == RECORD_TRACK:
        return Path("records/track_10min_16mb")
    return Path("records/track_non_record_16mb")


def _resolve_track_override(track_override: str) -> str:
    value = track_override.strip().lower()
    if not value:
        return ""
    if value in {"record", RECORD_TRACK}:
        return RECORD_TRACK
    if value in {"non-record", "non_record", NON_RECORD_TRACK}:
        return NON_RECORD_TRACK
    raise ValueError(
        f"Unsupported track_override {track_override!r}; expected one of "
        f"'record', 'non-record', {RECORD_TRACK!r}, or {NON_RECORD_TRACK!r}"
    )


def _manifest_for_packaging(
    manifest: dict[str, Any],
    *,
    track_override: str = "",
    submission_name_override: str = "",
) -> dict[str, Any]:
    resolved_track = _resolve_track_override(track_override)
    packaged = dict(manifest)
    if resolved_track:
        packaged["track"] = resolved_track
    if submission_name_override.strip():
        packaged["submission_name"] = submission_name_override.strip()
    return packaged


def _run_remote_root(run_id: str) -> str:
    return f"/runs/{run_id}"


def _relative_remote_path(root: str, path: str) -> Path:
    root_parts = tuple(part for part in PurePosixPath(root).parts if part != "/")
    path_parts = tuple(part for part in PurePosixPath(path).parts if part != "/")
    if path_parts[: len(root_parts)] == root_parts:
        return Path(*path_parts[len(root_parts) :])
    return Path(*path_parts)


def _download_run_tree(run_id: str, dest_dir: Path, *, overwrite: bool) -> Path:
    remote_root = _run_remote_root(run_id)
    entries = RESULTS_VOLUME.listdir(remote_root, recursive=True)
    if not entries:
        raise FileNotFoundError(f"No files found in results volume for run_id={run_id}")
    if dest_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{dest_dir} already exists; pass overwrite=True to replace it")
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        rel = _relative_remote_path(remote_root, entry.path)
        if not rel.parts:
            continue
        local_path = dest_dir / rel
        if entry.type.name == "DIRECTORY":
            local_path.mkdir(parents=True, exist_ok=True)
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("wb") as f:
            RESULTS_VOLUME.read_file_into_fileobj(entry.path, f)
    return dest_dir


def _load_run_manifest(local_run_dir: Path) -> dict[str, Any]:
    manifest_path = local_run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _ensure_local_run_dir(run_id: str, source_dir: str, *, overwrite_fetch: bool = False) -> Path:
    if source_dir:
        return Path(source_dir)
    local_run_dir = LOCAL_FETCH_ROOT / run_id
    if local_run_dir.exists():
        return local_run_dir
    return _download_run_tree(run_id, local_run_dir, overwrite=overwrite_fetch)


def _build_run_manifest(
    *,
    run_id: str,
    submission_name: str,
    track: str,
    variant: str,
    author: str,
    github_id: str,
    gpu_count: int,
    train_shards_requested: int,
    trainer_relpath: str,
    trainer_env: dict[str, str],
    trainer_command: list[str],
) -> dict[str, Any]:
    trainer_path = Path(trainer_relpath).resolve()
    return {
        "run_id": run_id,
        "submission_name": submission_name,
        "track": track,
        "variant": variant,
        "author": author,
        "github_id": github_id,
        "start_time_utc": _iso_utc(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "trainer_relpath": trainer_relpath,
        "trainer_source": trainer_relpath,
        "trainer_sha256": _sha256_file(trainer_path),
        "trainer_command": trainer_command,
        "trainer_env": trainer_env,
        "gpu_spec": {"type": "H100", "count": gpu_count},
        "train_shards_requested": train_shards_requested,
        "modal_env": os.environ.get("MODAL_ENVIRONMENT", "main"),
        "artifacts": {},
    }


def _clean_previous_outputs(run_id: str) -> None:
    for path in [
        REPO_DIR / "final_model.pt",
        REPO_DIR / "final_model.int8.ptz",
        REPO_DIR / "final_model.int6.ptz",
        REPO_DIR / "logs" / f"{run_id}.txt",
    ]:
        if path.exists():
            path.unlink()


def _run_training_job(request: dict[str, Any], *, expected_gpu_count: int) -> dict[str, Any]:
    DATA_VOLUME.reload()
    RESULTS_VOLUME.reload()
    _prepare_repo_data_links()
    data_state = _data_state(request["variant"])
    if data_state["train_shards_local"] < request["train_shards_requested"] or not data_state["tokenizer_exists"]:
        raise RuntimeError(
            f"Staged data is incomplete for {request['variant']}: {data_state}. "
            f"Run modal_pg.py::stage_data first."
        )

    run_id = request["run_id"]
    run_root = RESULTS_RUNS_ROOT / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = dict(request)
    manifest["status"] = "running"
    manifest["data_state"] = data_state
    manifest["artifacts"] = {}
    manifest["remote_run_dir"] = str(run_root)

    manifest_path = run_root / "run_manifest.json"
    _json_dump(manifest_path, manifest)
    trainer_relpath = request["trainer_relpath"]
    trainer_src = REPO_DIR / trainer_relpath
    trainer_dst = run_root / "train_gpt.py"
    _copy_if_exists(trainer_src, trainer_dst)
    manifest["artifacts"]["train_gpt.py"] = str(trainer_dst)
    _json_dump(manifest_path, manifest)

    gpu_lines, gpu_output = _gpu_inventory()
    (run_root / "nvidia_smi.txt").write_text(gpu_output, encoding="utf-8")
    manifest["artifacts"]["nvidia_smi.txt"] = str(run_root / "nvidia_smi.txt")
    if len(gpu_lines) != expected_gpu_count:
        manifest["status"] = "failed"
        manifest["error"] = f"Expected {expected_gpu_count} GPUs, saw {len(gpu_lines)}"
        _json_dump(manifest_path, manifest)
        RESULTS_VOLUME.commit()
        raise RuntimeError(manifest["error"])

    launcher_log_path = run_root / "launcher.log"
    trainer_log_src = REPO_DIR / "logs" / f"{run_id}.txt"
    trainer_log_dst = run_root / "train.log"

    _clean_previous_outputs(run_id)
    env = os.environ.copy()
    env.update(request["trainer_env"])
    return_code = 0
    try:
        return_code = _run_command_tee(
            request["trainer_command"],
            cwd=REPO_DIR,
            env=env,
            tee_path=launcher_log_path,
        )
        _copy_if_exists(trainer_log_src, trainer_log_dst)
        if not trainer_log_dst.exists():
            _copy_if_exists(launcher_log_path, trainer_log_dst)

        if _copy_if_exists(REPO_DIR / "final_model.int8.ptz", run_root / "final_model.int8.ptz"):
            manifest["artifacts"]["final_model.int8.ptz"] = str(run_root / "final_model.int8.ptz")
        if _copy_if_exists(REPO_DIR / "final_model.int6.ptz", run_root / "final_model.int6.ptz"):
            manifest["artifacts"]["final_model.int6.ptz"] = str(run_root / "final_model.int6.ptz")
        if _copy_if_exists(REPO_DIR / "final_model.pt", run_root / "final_model.pt"):
            manifest["artifacts"]["final_model.pt"] = str(run_root / "final_model.pt")
        if trainer_log_dst.exists():
            manifest["artifacts"]["train.log"] = str(trainer_log_dst)
            metrics = _parse_train_log(trainer_log_dst.read_text(encoding="utf-8", errors="replace"))
            manifest["metrics"] = metrics
        manifest["status"] = "succeeded" if return_code == 0 else "failed"
        manifest["trainer_return_code"] = return_code
        if return_code != 0:
            manifest["error"] = f"Trainer exited with code {return_code}"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["artifacts"]["launcher.log"] = str(launcher_log_path)
        _json_dump(manifest_path, manifest)
        RESULTS_VOLUME.commit()

    if return_code != 0:
        raise RuntimeError(f"Trainer exited with code {return_code}")
    return manifest


@APP.function(
    image=IMAGE,
    cpu=4,
    memory=16384,
    timeout=3 * 60 * 60,
    ephemeral_disk=EPHEMERAL_DISK_MIB,
    volumes={
        str(REMOTE_PGDATA_ROOT): DATA_VOLUME,
    },
)
def _stage_data_remote(variant: str = DEFAULT_VARIANT, train_shards: int = DEFAULT_TRAIN_SHARDS, force: bool = False) -> dict[str, Any]:
    _prepare_repo_data_links()
    before = _data_state(variant)
    if not force and before["train_shards_local"] >= train_shards and before["tokenizer_exists"]:
        before["skipped_download"] = True
        return before

    _stage_variant_into_volume(variant, train_shards)
    DATA_VOLUME.commit()
    after = _data_state(variant)
    after["skipped_download"] = False
    return after


@APP.function(
    image=IMAGE,
    gpu="H100",
    timeout=60 * 60,
    ephemeral_disk=EPHEMERAL_DISK_MIB,
    volumes={
        str(REMOTE_PGDATA_ROOT): DATA_VOLUME,
        str(REMOTE_RESULTS_ROOT): RESULTS_VOLUME,
    },
)
def _smoke_remote(request: dict[str, Any]) -> dict[str, Any]:
    return _run_training_job(request, expected_gpu_count=1)


@APP.function(
    image=IMAGE,
    gpu="H100:8",
    timeout=2 * 60 * 60,
    ephemeral_disk=EPHEMERAL_DISK_MIB,
    volumes={
        str(REMOTE_PGDATA_ROOT): DATA_VOLUME,
        str(REMOTE_RESULTS_ROOT): RESULTS_VOLUME,
    },
)
def _benchmark_remote(request: dict[str, Any]) -> dict[str, Any]:
    return _run_training_job(request, expected_gpu_count=8)


def _build_trainer_env(
    *,
    run_id: str,
    variant: str,
    iterations: int,
    max_wallclock_seconds: float,
    val_loss_every: int,
    train_log_every: int,
    train_batch_tokens: int,
    val_batch_size: int,
    train_seq_len: int,
    extra_env: dict[str, str],
) -> dict[str, str]:
    dataset_dir_name, tokenizer_filename = _variant_paths(variant)
    env = {
        "NCCL_IB_DISABLE": "1",
        "OMP_NUM_THREADS": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "RUN_ID": run_id,
        "DATA_PATH": str(REPO_DIR / "data" / "datasets" / dataset_dir_name),
        "TOKENIZER_PATH": str(REPO_DIR / "data" / "tokenizers" / tokenizer_filename),
        "VOCAB_SIZE": variant[2:],
        "ITERATIONS": str(iterations),
        "MAX_WALLCLOCK_SECONDS": str(max_wallclock_seconds),
        "VAL_LOSS_EVERY": str(val_loss_every),
        "TRAIN_LOG_EVERY": str(train_log_every),
        "TRAIN_BATCH_TOKENS": str(train_batch_tokens),
        "VAL_BATCH_SIZE": str(val_batch_size),
        "TRAIN_SEQ_LEN": str(train_seq_len),
    }
    env.update(extra_env)
    return env


def _build_trainer_command(nproc_per_node: int, trainer_relpath: str) -> list[str]:
    return [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        trainer_relpath,
    ]


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


@APP.local_entrypoint()
def stage_data(
    variant: str = DEFAULT_VARIANT,
    train_shards: int = DEFAULT_TRAIN_SHARDS,
    force: bool = False,
) -> None:
    result = _stage_data_remote.remote(variant=variant, train_shards=train_shards, force=force)
    _print_json(result)


@APP.local_entrypoint()
def smoke(
    run_id: str = "",
    submission_name: str = "Modal 1xH100 Smoke",
    variant: str = DEFAULT_VARIANT,
    train_shards: int = 1,
    author: str = "",
    github_id: str = "",
    trainer_path: str = DEFAULT_TRAINER_PATH,
    extra_env: str = "",
    ensure_data: bool = True,
) -> None:
    resolved_run_id = run_id or f"{_utc_now():%Y%m%d_%H%M%S}_{_slugify(submission_name)}_{uuid4().hex[:8]}"
    if ensure_data:
        _stage_data_remote.remote(variant=variant, train_shards=train_shards, force=False)
    trainer_env = _build_trainer_env(
        run_id=resolved_run_id,
        variant=variant,
        iterations=20,
        max_wallclock_seconds=0.0,
        val_loss_every=10,
        train_log_every=1,
        train_batch_tokens=65536,
        val_batch_size=8192,
        train_seq_len=1024,
        extra_env=_parse_extra_env(extra_env),
    )
    request = _build_run_manifest(
        run_id=resolved_run_id,
        submission_name=submission_name,
        track=NON_RECORD_TRACK,
        variant=variant,
        author=author or _default_author(),
        github_id=github_id or _default_github_id(),
        gpu_count=1,
        train_shards_requested=train_shards,
        trainer_relpath=trainer_path,
        trainer_env=trainer_env,
        trainer_command=_build_trainer_command(1, trainer_path),
    )
    result = _smoke_remote.remote(request)
    _print_json(result)


def _benchmark_entrypoint(
    *,
    submission_name: str,
    track: str,
    run_id: str,
    variant: str,
    train_shards: int,
    author: str,
    github_id: str,
    trainer_path: str,
    extra_env: str,
    ensure_data: bool,
    iterations: int,
    max_wallclock_seconds: float,
    val_loss_every: int,
    train_log_every: int,
    train_batch_tokens: int,
    val_batch_size: int,
    train_seq_len: int,
) -> None:
    resolved_run_id = run_id or f"{_utc_now():%Y%m%d_%H%M%S}_{_slugify(submission_name)}_{uuid4().hex[:8]}"
    if ensure_data:
        _stage_data_remote.remote(variant=variant, train_shards=train_shards, force=False)
    trainer_env = _build_trainer_env(
        run_id=resolved_run_id,
        variant=variant,
        iterations=iterations,
        max_wallclock_seconds=max_wallclock_seconds,
        val_loss_every=val_loss_every,
        train_log_every=train_log_every,
        train_batch_tokens=train_batch_tokens,
        val_batch_size=val_batch_size,
        train_seq_len=train_seq_len,
        extra_env=_parse_extra_env(extra_env),
    )
    request = _build_run_manifest(
        run_id=resolved_run_id,
        submission_name=submission_name,
        track=track,
        variant=variant,
        author=author or _default_author(),
        github_id=github_id or _default_github_id(),
        gpu_count=8,
        train_shards_requested=train_shards,
        trainer_relpath=trainer_path,
        trainer_env=trainer_env,
        trainer_command=_build_trainer_command(8, trainer_path),
    )
    result = _benchmark_remote.remote(request)
    _print_json(result)


@APP.local_entrypoint()
def benchmark_non_record(
    run_id: str = "",
    submission_name: str = DEFAULT_NON_RECORD_NAME,
    variant: str = DEFAULT_VARIANT,
    train_shards: int = DEFAULT_TRAIN_SHARDS,
    author: str = "",
    github_id: str = "",
    trainer_path: str = DEFAULT_TRAINER_PATH,
    extra_env: str = "",
    ensure_data: bool = True,
    iterations: int = 20000,
    max_wallclock_seconds: float = 600.0,
    val_loss_every: int = 200,
    train_log_every: int = 50,
    train_batch_tokens: int = 524288,
    val_batch_size: int = 524288,
    train_seq_len: int = 1024,
) -> None:
    _benchmark_entrypoint(
        submission_name=submission_name,
        track=NON_RECORD_TRACK,
        run_id=run_id,
        variant=variant,
        train_shards=train_shards,
        author=author,
        github_id=github_id,
        trainer_path=trainer_path,
        extra_env=extra_env,
        ensure_data=ensure_data,
        iterations=iterations,
        max_wallclock_seconds=max_wallclock_seconds,
        val_loss_every=val_loss_every,
        train_log_every=train_log_every,
        train_batch_tokens=train_batch_tokens,
        val_batch_size=val_batch_size,
        train_seq_len=train_seq_len,
    )


@APP.local_entrypoint()
def benchmark_record(
    run_id: str = "",
    submission_name: str = DEFAULT_RECORD_NAME,
    variant: str = DEFAULT_VARIANT,
    train_shards: int = DEFAULT_TRAIN_SHARDS,
    author: str = "",
    github_id: str = "",
    trainer_path: str = DEFAULT_TRAINER_PATH,
    extra_env: str = "",
    ensure_data: bool = True,
    iterations: int = 20000,
    max_wallclock_seconds: float = 600.0,
    val_loss_every: int = 200,
    train_log_every: int = 50,
    train_batch_tokens: int = 524288,
    val_batch_size: int = 524288,
    train_seq_len: int = 1024,
) -> None:
    _benchmark_entrypoint(
        submission_name=submission_name,
        track=RECORD_TRACK,
        run_id=run_id,
        variant=variant,
        train_shards=train_shards,
        author=author,
        github_id=github_id,
        trainer_path=trainer_path,
        extra_env=extra_env,
        ensure_data=ensure_data,
        iterations=iterations,
        max_wallclock_seconds=max_wallclock_seconds,
        val_loss_every=val_loss_every,
        train_log_every=train_log_every,
        train_batch_tokens=train_batch_tokens,
        val_batch_size=val_batch_size,
        train_seq_len=train_seq_len,
    )


@APP.local_entrypoint()
def fetch_run(run_id: str, dest_root: str = str(LOCAL_FETCH_ROOT), overwrite: bool = False) -> None:
    dest_dir = Path(dest_root) / run_id
    local_dir = _download_run_tree(run_id, dest_dir, overwrite=overwrite)
    print(local_dir)


@APP.local_entrypoint()
def package_submission(
    run_id: str,
    source_dir: str = "",
    overwrite: bool = False,
    overwrite_fetch: bool = False,
    track_override: str = "",
    submission_name_override: str = "",
) -> None:
    local_run_dir = _ensure_local_run_dir(run_id, source_dir, overwrite_fetch=overwrite_fetch)
    manifest = _manifest_for_packaging(
        _load_run_manifest(local_run_dir),
        track_override=track_override,
        submission_name_override=submission_name_override,
    )
    train_log_path = local_run_dir / "train.log"
    trainer_path = local_run_dir / "train_gpt.py"
    if not train_log_path.is_file():
        raise FileNotFoundError(f"Missing train.log in {local_run_dir}")
    if not trainer_path.is_file():
        raise FileNotFoundError(f"Missing train_gpt.py in {local_run_dir}")

    metrics = manifest.get("metrics") or _parse_train_log(train_log_path.read_text(encoding="utf-8", errors="replace"))
    manifest["metrics"] = metrics
    submission_json = _build_submission_json(manifest)
    record_dir_name = f"{manifest['start_time_utc'][:10]}_{_slugify(manifest['submission_name'])}"
    target_dir = _record_base_dir(manifest["track"]) / record_dir_name
    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{target_dir} already exists; pass overwrite=True to replace it")
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trainer_path, target_dir / "train_gpt.py")
    shutil.copy2(train_log_path, target_dir / "train.log")
    (target_dir / "README.md").write_text(_build_submission_readme(manifest), encoding="utf-8")
    (target_dir / "submission.json").write_text(json.dumps(submission_json, indent=2) + "\n", encoding="utf-8")
    print(target_dir)
