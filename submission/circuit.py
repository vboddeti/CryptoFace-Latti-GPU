"""Describe the native CryptoFace embedding circuit in the workload manifest format."""

from __future__ import annotations

import json
import math
from pathlib import Path

from gpu_runtime import SUBMISSION_DIR, input_level

MANIFEST = SUBMISSION_DIR / "circuit_manifest.json"


def describe_circuit(task: Path, graph: Path, cfg: dict) -> dict:
    layout = json.loads((task / "task_config.json").read_text())
    params = json.loads((task / "ckks_parameter.json").read_text())["param0"]
    compiled = json.loads(graph.read_text())
    ckks = compiled["parameter"]
    names = cfg["input_names"]
    level = input_level(task, names)
    inputs = [layout["task_input_param"][name] for name in names]
    output = layout["task_output_param"]["output"]
    if not (
        compiled["algorithm"] == "CKKS"
        and ckks["btp_param_name"] == params["param_name"]
        and ckks["n"] == params["poly_modulus_degree"] == cfg["poly_modulus_degree"]
        and ckks["scale"] == 1 << params["log_default_scale"]
        and ckks["q"] == params["q"] and len(ckks["q"]) == cfg["q_limbs"]
        and ckks["p"] == params["p"] and len(ckks["p"]) == cfg["p_limbs"]
        and level == ckks["btp_output_level"] == params["n_mult_level"]
        and layout["use_btp"] and layout["pack_style"] == "multiplexed"
        and all(x["ckks_parameter_id"] == "param0" for x in [*inputs, output])
        and output["channel"] == cfg["embedding_dim"]
        and sum(op["type"] == "bootstrap" for op in compiled["compute"].values())
        == cfg["physical_bootstraps_per_image"]
    ):
        raise ValueError("CKKS parameters or circuit layout disagree with the compiled task")

    return {
        "schema_version": 1,
        "artifact_id": "cryptoface-net4-64-latti-gpu-v1",
        "ckks": {
            "logn": int(math.log2(ckks["n"])),
            "logq": [round(math.log2(q)) for q in ckks["q"]],
            "logp": [round(math.log2(p)) for p in ckks["p"]],
            "logscale": params["log_default_scale"],
            "ringtype": "standard",
        },
        "circuit": {
            "input_level": level,
            "input_shapes": [[1, x["channel"], *x["shape"]] for x in inputs],
            "output_shape": [1, output["channel"]],
            "bootstrap_slots": [ckks["slots"]],
            "rotation_galois_elements": sorted({
                node["galois_element"] for node in compiled["data"].values()
                if "galois_element" in node
            }),
        },
    }


def validate_circuit(task: Path, graph: Path, cfg: dict) -> int:
    manifest = json.loads(MANIFEST.read_text())
    if manifest != describe_circuit(task, graph, cfg):
        raise ValueError("Circuit manifest does not match the Latti task")
    return manifest["circuit"]["input_level"]
