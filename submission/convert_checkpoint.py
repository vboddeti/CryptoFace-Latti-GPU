"""Convert the official CryptoFace backbone to the Latti-AI graph's HDF5 inputs."""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import torch
import yaml

from bootstrap import digest
from common import load_submission_config


def check_config(cfg: dict, recipe_config: Path) -> None:
    """Only checkpoint acquisition and repository links differ from the build recipe."""
    reference = yaml.safe_load(recipe_config.read_text())["cryptoface"]
    for key in ("latti_ai_repo", "lattisense_repo"):
        reference.pop(key)
    checkpoint_keys = {"ckpt_hf_repo", "ckpt_hf_file", "ckpt_path", "ckpt_sha256"}
    if {k: v for k, v in cfg.items() if k not in checkpoint_keys} != reference:
        raise ValueError("Numerical configuration differs from the pinned build recipe")


def herpn(state: dict, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor the quadratic into a monic polynomial and a downstream channel scale."""
    gain = state[prefix + "weight"]
    bias = state[prefix + "bias"]
    m0, m1, m2 = (state[f"{prefix}bn{i}.running_mean"] for i in range(3))
    v0, v1, v2 = (state[f"{prefix}bn{i}.running_var"] + 1e-5 for i in range(3))
    denom1 = 2 * torch.sqrt(v1)
    denom2 = torch.sqrt(8 * math.pi * v2)
    quadratic = gain / denom2
    linear = gain / denom1
    constant = bias + gain * (
        (1 - m0) / torch.sqrt(2 * math.pi * v0)
        - m1 / denom1
        - (1 + math.sqrt(2) * m2) / denom2
    )
    return torch.cat([constant / quadratic, linear / quadratic]), quadratic


def batch_norm(state: dict, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    scale = state[prefix + "weight"] / torch.sqrt(state[prefix + "running_var"] + 1e-5)
    return scale, state[prefix + "bias"] - state[prefix + "running_mean"] * scale


def convert_backbone(state: dict) -> dict:
    """Fold CryptoFace's four patch networks in the graph's parameter order."""
    state = {key: value.flatten() for key, value in state.items()}
    result = {}
    projections = {}
    output_std = torch.sqrt(state["bn.running_var"] + 1e-5)
    output_bias = (state["linear.bias"] - state["bn.running_mean"]) / output_std / 4
    weights = state["linear.weight"].reshape(256, 1024) / output_std[:, None]

    for patch in range(4):
        net = f"nets.{patch}."
        result[net + "conv0.weight"] = state[net + "conv.weight"]
        result[net + "conv0.bias"] = torch.zeros(16)
        for block in range(5):
            src = f"{net}layers.{block}."
            dst = f"{net}layer{block}."
            for index in (1, 2):
                poly, scale = herpn(state, f"{src}herpn{index}.")
                if index == 1:
                    residual_scale = scale
                result[f"{dst}poly{index}.weight"] = poly
                kernel = state[f"{src}conv{index}.weight"].reshape(-1, len(scale), 3, 3)
                result[f"{dst}conv{index}.weight"] = kernel * scale[None, :, None, None]
                result[f"{dst}conv{index}.bias"] = torch.zeros(kernel.shape[0])

            if block in (1, 3):
                scale, bias = batch_norm(state, src + "shortcut.1.")
                kernel = state[src + "shortcut.0.weight"].reshape(-1, len(residual_scale))
                result[dst + "shortcut.weight"] = kernel * residual_scale * scale[:, None]
                result[dst + "shortcut.bias"] = bias
            else:
                result[dst + "shortcut.weight"] = residual_scale
                result[dst + "shortcut.bias"] = torch.zeros_like(residual_scale)

        poly, pool_scale = herpn(state, net + "herpnpool.herpn.")
        result[net + "pool.poly.weight"] = poly
        scale, bias = batch_norm(state, net + "bn.")
        # Each pooled feature map contributes four adjacent projection inputs.
        weight = weights[:, patch * 256:(patch + 1) * 256]
        projections[f"linears.{patch}.weight"] = weight * (scale * pool_scale.repeat_interleave(4))
        projections[f"linears.{patch}.bias"] = output_bias + weight @ bias

    result.update(projections)
    return result


def export_model(recipe_config: Path, destination: Path) -> None:
    cfg = load_submission_config(resolve_checkpoint=True)
    check_config(cfg, recipe_config)
    torch.set_num_threads(1)
    checkpoint = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=True)
    tensors = convert_backbone(checkpoint["backbone"])
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with h5py.File(path, "w") as output:
            for name, value in tensors.items():
                output.create_dataset(name, data=value.flatten().double().numpy())
        if digest(path) != cfg["model_parameters_sha256"]:
            raise ValueError("Converted CryptoFace model checksum mismatch")
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_config", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_model(args.recipe_config, args.destination)
