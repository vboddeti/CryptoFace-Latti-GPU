"""Build the model I/O adapter alongside the verified, pinned GPU runtime."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from gpu_runtime import (
    ARTIFACT_ROOT, BUILD_MANIFEST, HEONGPU_LIBRARY_DIR, LATTI_AI_BUILD, LATTI_AI_SOURCE,
    LATTIGO_LIBRARY_DIR, RUNTIME_LIBRARY, SUBMISSION_DIR, runtime_environment, sha256_file,
)

SOURCES = SUBMISSION_DIR / "packed_model"


def runtime_dir() -> Path:
    identity = hashlib.sha256(BUILD_MANIFEST.read_bytes())
    for path in [Path(__file__), *sorted(SOURCES.iterdir())]:
        if path.is_file():
            identity.update(path.read_bytes())
    return ARTIFACT_ROOT / ("packed-" + identity.hexdigest()[:20])


def packed_environment(gpu: int | None = None) -> dict[str, str]:
    env = runtime_environment(gpu)
    library = runtime_dir() / RUNTIME_LIBRARY.name
    env["LD_PRELOAD"] = env["LD_PRELOAD"].replace(str(RUNTIME_LIBRARY), str(library))
    return env


def _build(work: Path) -> None:
    # The Go handle table must live in the same runtime as the existing CKKS
    # operations. Reuse the pinned CMake objects and change only the SDK archive.
    sdk = LATTIGO_LIBRARY_DIR.resolve()
    env = os.environ.copy()
    go_cache = LATTI_AI_SOURCE.resolve().parents[1] / "cache"
    env.update(GOMODCACHE=str(go_cache / "go-mod"), GOCACHE=str(go_cache / "go-build"))
    overlay = work / "overlay.json"
    overlay.write_text(json.dumps({"Replace": {str(sdk / "packed.go"): str(SOURCES / "packed.go")}}))
    archive = work / "liblattigo.a"
    subprocess.run(["go", "build", "-overlay", str(overlay), "-buildmode=c-archive",
                    "-o", str(archive), "."], cwd=sdk, env=env, check=True)
    backend = LATTI_AI_BUILD / "inference"
    link_dir = backend / "lattisense"
    link = shlex.split((link_dir / "CMakeFiles/lattisense.dir/link.txt").read_text())
    link[link.index(str(sdk / "liblattigo.a"))] = str(archive)
    link[link.index("-o") + 1] = str(work / RUNTIME_LIBRARY.name)
    link = [flag for flag in link if not flag.startswith("-Wl,--dependency-file=")]
    subprocess.run(link, cwd=link_dir, check=True)

    native = SUBMISSION_DIR / "native"
    inference = LATTI_AI_SOURCE / "inference"
    interface = work / "inference/interface"
    interface.mkdir(parents=True)
    for name in ("inference_client", "inference_server"):
        for suffix in (".cpp", ".h"):
            shutil.copy(inference / "interface" / (name + suffix), interface)
    task = work / "inference/inference_task"
    task.mkdir()
    shutil.copy(inference / "inference_task/inference_process.cpp", task)
    shutil.copy(native / "latti_stage_runtime.cpp", work)
    for patch in (native / "latti-stage-interface.patch", native / "latti-gpu-matching.patch",
                  SOURCES / "adapter.patch", SOURCES / "public-encryption.patch"):
        subprocess.run(["patch", "--batch", "-p1", "-i", str(patch)], cwd=work, check=True)

    includes = [work / "inference", work, SOURCES, inference, inference / "inference_task",
                inference / "lib", inference / "lattisense", inference / "lattisense/lib"]
    command = [
        os.environ["CXX"], "-maes", "-fopenmp", "-O3", "-DNDEBUG", "-std=gnu++20", "-fPIC",
        "-DINFERENCE_SDK_ENABLE_GPU", "-D_GLIBCXX_USE_CXX11_ABI=1", "-DH5_BUILT_AS_DYNAMIC_LIB",
        f'-DSOURCE_PATH="{inference}"', *[f"-I{path}" for path in includes],
        "latti_stage_runtime.cpp", "inference/interface/inference_client.cpp",
        "inference/interface/inference_server.cpp", "inference/inference_task/inference_process.cpp",
        "-o", "latti_stage_runtime", f"-Wl,-rpath-link,{HEONGPU_LIBRARY_DIR}",
        "-Wl,--start-group", str(backend / "inference_task/libinference_task.a"),
        str(backend / "fhe_layers/libfhe_layers.a"), str(backend / "liblog.a"), "-Wl,--end-group",
        str(work / RUNTIME_LIBRARY.name), "-lhdf5", "-ldl", "-lm", "-lrt", "-pthread",
    ]
    subprocess.run(command, cwd=work, check=True)


def ensure_packed_runtime() -> Path:
    target = runtime_dir()
    with (ARTIFACT_ROOT / "packed-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=ARTIFACT_ROOT, prefix="packing-") as tmp:
                work = Path(tmp)
                _build(work)
                release = work / "release"
                release.mkdir()
                hashes = {}
                for name in ("latti_stage_runtime", RUNTIME_LIBRARY.name):
                    (work / name).rename(release / name)
                    hashes[name] = sha256_file(release / name)
                (release / "hashes.json").write_text(json.dumps(hashes))
                release.rename(target)
        hashes = json.loads((target / "hashes.json").read_text())
        for name in ("latti_stage_runtime", RUNTIME_LIBRARY.name):
            if sha256_file(target / name) != hashes[name]:
                raise ValueError(f"Packed runtime checksum mismatch for {name}")
    return target / "latti_stage_runtime"
