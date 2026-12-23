#!/usr/bin/env python3
"""Stage 3: encode and persist the server-owned GPU model."""

from __future__ import annotations

if __name__ == "__main__":
    from bootstrap import ensure_environment
    ensure_environment()

import fcntl
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from circuit import validate_circuit
from common import get_face_params, load_submission_config, mute_logs
from packed_runtime import ensure_packed_runtime, packed_environment
from gpu_runtime import (
    BUILD_MANIFEST,
    MODEL_DIR,
    SUBMISSION_BUILD_DIR,
    validate_input_level,
    validate_public_context,
    atomic_write_json,
    directory_size,
    require_runtime,
    sha256_file,
    validate_packed_files,
)


def prepare_model(task_dir: Path, cfg: dict, binary: Path) -> dict:
    identity = {
        "schema_version": 3,
        "model_parameters_sha256": cfg["model_parameters_sha256"],
        "mega_ag_sha256": cfg["mega_ag_sha256"],
        "packer_sha256": sha256_file(binary),
        "library_sha256": sha256_file(binary.parent / "liblattisense.so"),
    }
    manifest = task_dir / "packed.json"
    if manifest.is_file() and not manifest.is_symlink():
        try:
            cached = json.loads(manifest.read_text())
            if all(cached.get(key) == value for key, value in identity.items()):
                validate_packed_files(task_dir, cfg, cached["packed_sha256"])
                return {**cached, "task_dir": str(task_dir.resolve())}
        except (OSError, ValueError, KeyError):
            pass

    with tempfile.TemporaryDirectory(dir=task_dir.parent.parent, prefix="latti-pack-") as tmp:
        candidate = Path(tmp) / "task"
        server = candidate / "server"
        shutil.copytree(MODEL_DIR / "server", server)
        subprocess.run([str(binary), "pack", "--task-dir", str(candidate)],
                       env=packed_environment(), check=True)
        (server / "model_parameters.h5").unlink()
        shutil.copytree(SUBMISSION_BUILD_DIR.resolve().parent / "matching-task", candidate / "matching-task")
        packed = server / "packed.bin"
        record = {
            **identity,
            "packed_sha256": sha256_file(packed),
            "packed_model_size_bytes": packed.stat().st_size,
            "server_files_size_bytes": directory_size(candidate),
        }
        atomic_write_json(candidate / "packed.json", record)
        validate_packed_files(candidate, cfg, record["packed_sha256"])
        if task_dir.exists():
            task_dir.rename(Path(tmp) / "stale")
        candidate.rename(task_dir)
    return {**record, "task_dir": str(task_dir.resolve())}


def main() -> None:
    mute_logs()
    cfg = load_submission_config()
    size_file = get_face_params(0).iodir().parent / "current_size.txt"
    if not size_file.is_file():
        raise FileNotFoundError(f"Missing benchmark size marker: {size_file}")
    params = get_face_params(int(size_file.read_text().strip()))
    started = time.monotonic()
    require_runtime(cfg)
    eval_context = params.iodir() / "public_keys" / "eval_context.bin"
    if not eval_context.is_file():
        raise FileNotFoundError(
            f"Missing public evaluation context: {eval_context}; run stage 2 first"
        )

    validate_public_context(eval_context)
    validate_circuit(MODEL_DIR / "server", MODEL_DIR / "server/mega_ag.json", cfg)
    server_data_root = params.get_server_data_dir()
    server_data_root.mkdir(parents=True, exist_ok=True)
    task_dir = server_data_root / f"latti-{cfg['mega_ag_sha256'][:24]}"
    binary = ensure_packed_runtime()
    with (server_data_root.parent / "latti-pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Never delete unrelated data or silently charge it to this workload.
        if any(path != task_dir for path in server_data_root.iterdir()):
            raise ValueError("Unrelated artifacts in io/server_data; use a clean benchmark directory")
        reference = prepare_model(task_dir, cfg, binary)
        validate_input_level(eval_context.parent, task_dir / "server", cfg)
    atomic_write_json(params.iodir() / "server_model.json", reference)
    build_manifest = json.loads(BUILD_MANIFEST.read_text())
    atomic_write_json(
        params.iodir() / "provenance.json",
        {
            "schema_version": 1,
            "submission": "CryptoFace Latti source-built H200 GPU",
            "latti_ai_commit": cfg["latti_ai_commit"],
            "lattisense_commit": cfg["lattisense_commit"],
            "heongpu_commit": cfg["heongpu_commit"],
            "packed_runtime_sha256": reference["library_sha256"],
            "packed_native_binary_sha256": reference["packer_sha256"],
            "runtime_sha256": build_manifest["artifacts"]["lattisense_runtime"]["sha256"],
            "native_binary_sha256": build_manifest["artifacts"]["native_binary"]["sha256"],
            "security_classical_bits": cfg["security_classical_bits"],
            "poly_modulus_degree": cfg["poly_modulus_degree"],
            "q_limbs": cfg["q_limbs"],
            "p_limbs": cfg["p_limbs"],
            "physical_bootstraps_per_image": cfg["physical_bootstraps_per_image"],
            "cuda_architecture": cfg["cuda_architecture"],
        },
    )
    print(
        f"[server_preprocess_model] Packed model ready in io/server_data in "
        f"{time.monotonic() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
