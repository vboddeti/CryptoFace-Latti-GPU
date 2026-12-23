"""Checkpoint source and build configuration contract tests."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from convert_checkpoint import check_config


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cfg = common.load_submission_config()
        self.cfg["ckpt_sha256"] = hashlib.sha256(b"test file").hexdigest()
        self.local = self.root / self.cfg["ckpt_path"]
        self.local.parent.mkdir(parents=True)

    def test_local_override_and_checksum(self):
        with patch.object(common, "_REPO_ROOT", self.root), patch("huggingface_hub.hf_hub_download") as hf:
            self.local.write_bytes(b"test file")
            self.assertEqual(common._resolve_checkpoint(self.cfg), str(self.local))
            self.local.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                common._resolve_checkpoint(self.cfg)
            hf.assert_not_called()

    def test_missing_local_checkpoint_uses_reference_repo_and_checks_download(self):
        cached = self.root / "cached.ckpt"
        with patch.object(common, "_REPO_ROOT", self.root), patch(
            "huggingface_hub.hf_hub_download", return_value=str(cached)
        ) as hf:
            cached.write_bytes(b"test file")
            self.assertEqual(common._resolve_checkpoint(self.cfg), str(cached))
            hf.assert_called_once_with(repo_id="halmsu/cryptoface-v1", filename="backbone-64x64.ckpt")
            cached.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                common._resolve_checkpoint(self.cfg)

    def test_non_setup_stages_do_not_resolve_checkpoint(self):
        with patch.object(common, "_resolve_checkpoint") as resolve:
            common.load_submission_config(resolve_checkpoint=False)
            resolve.assert_not_called()

    def test_recipe_rejects_changed_numerical_settings(self):
        reference = {key: value for key, value in self.cfg.items() if not key.startswith("ckpt_")}
        reference.update(latti_ai_repo="repo", lattisense_repo="repo")
        path = self.root / "config.yml"
        path.write_text(yaml.safe_dump({"cryptoface": reference}))
        check_config(self.cfg, path)
        for key in ("model_parameters_sha256", "q_limbs", "input_size", "mega_ag_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Numerical configuration"):
                check_config({**self.cfg, key: None}, path)


if __name__ == "__main__":
    unittest.main()
