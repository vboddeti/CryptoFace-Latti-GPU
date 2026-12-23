"""Stage 3 cache lifecycle tests. No inference or native libraries required."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_runtime
from client_decrypt_decode import checked_score
import server_preprocess_model as stage


class PackedModelTest(unittest.TestCase):
    def test_score_range_and_finiteness(self):
        for score in (0.125, -0.15, 1.00001, -2.0, 2.0):
            self.assertEqual(checked_score(score, 0), score)
        for score in (2.00001, -2.00001, float("nan"), float("inf")):
            with self.assertRaisesRegex(RuntimeError, "pair 0"):
                checked_score(score, 0)

    def test_replace_raw_cache_reuse_and_recover_from_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            server = source / "server"
            shutil.copytree(gpu_runtime.ASSET_DIR / "model/server", server)
            raw = server / "model_parameters.h5"
            raw.write_bytes(b"source")
            cfg = {
                "model_parameters_sha256": gpu_runtime.sha256_file(raw),
                "mega_ag_sha256": gpu_runtime.sha256_file(server / "mega_ag.json"),
            }
            task = root / "io/server_data/latti-test"
            shutil.copytree(source, task)
            matching = root / "matching-task"
            matching.mkdir()
            graph = matching / "graph"
            graph.write_bytes(b"matching graph")
            binary = root / "packer"
            binary.touch()
            (root / "liblattisense.so").touch()

            def pack(command, *, env, check):
                self.assertEqual(command[:3], [str(binary), "pack", "--task-dir"])
                self.assertTrue(check)
                candidate = Path(command[3]) / "server"
                self.assertEqual((candidate / raw.name).read_bytes(), raw.read_bytes())
                (candidate / "packed.bin").write_bytes(b"encoded")

            with (
                mock.patch.object(stage, "MODEL_DIR", source),
                mock.patch.object(stage, "SUBMISSION_BUILD_DIR", root / "build"),
                mock.patch.object(gpu_runtime, "MATCHING_DIGESTS", {"graph": gpu_runtime.sha256_file(graph)}),
                mock.patch.object(gpu_runtime, "MODEL_DIR", source),
                mock.patch.object(stage, "packed_environment", return_value={}),
                mock.patch.object(stage.subprocess, "run", side_effect=pack) as run,
            ):
                record = stage.prepare_model(task, cfg, binary)
                self.assertFalse((task / "server" / raw.name).exists())
                packed = task / "server/packed.bin"
                self.assertEqual(record["packed_model_size_bytes"], packed.stat().st_size)
                self.assertEqual(record["packed_sha256"], gpu_runtime.sha256_file(packed))
                self.assertEqual(stage.prepare_model(task, cfg, binary), record)
                self.assertEqual(run.call_count, 1)
                packed.write_bytes(b"damaged")
                self.assertEqual(stage.prepare_model(task, cfg, binary), record)
                self.assertEqual(packed.read_bytes(), b"encoded")
                self.assertEqual(run.call_count, 2)
                staged_graph = task / "matching-task/graph"
                staged_graph.write_bytes(b"tampered")
                self.assertEqual(stage.prepare_model(task, cfg, binary), record)
                self.assertEqual(staged_graph.read_bytes(), graph.read_bytes())
                self.assertEqual(run.call_count, 3)
                shutil.rmtree(source)
                shutil.rmtree(matching)
                gpu_runtime.validate_packed_files(task, cfg, record["packed_sha256"])

    def test_input_levels_must_match_all_branches_and_persisted_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = gpu_runtime.ASSET_DIR / "model/client"
            config = json.loads((task / "task_config.json").read_text())
            cfg = {"input_names": config["task_input_id"]}
            public = root / "input_level.txt"
            with self.assertRaises(FileNotFoundError):
                gpu_runtime.validate_input_level(root, task, cfg)
            public.write_text("16\n")
            for role in ("client", "server"):
                gpu_runtime.validate_input_level(root, task.parent / role, cfg)
            public.write_text("15\n")
            with self.assertRaisesRegex(ValueError, "input-level mismatch"):
                gpu_runtime.validate_input_level(root, task, cfg)
            config["task_input_param"][cfg["input_names"][0]]["level"] = 15
            (root / "task_config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                gpu_runtime.input_level(root, cfg["input_names"])

    def test_encryption_uses_only_public_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval_context.bin"
            header = (3).to_bytes(4, "little") + b"par"
            for flags in (b"", b"\x01\x01", b"\x00\x00"):
                path.write_bytes(header + flags)
                with self.assertRaises(ValueError):
                    gpu_runtime.validate_public_context(path)
            path.write_bytes(header + b"\x00\x01")
            gpu_runtime.validate_public_context(path)
            command = gpu_runtime.encryption_command(Path("adapter"), path)
            self.assertNotIn("--secret-context", command)
            self.assertEqual(command[command.index("--eval-context") + 1], str(path))
