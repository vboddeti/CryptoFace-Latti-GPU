"""Validate the workload manifest against the packaged Latti circuit."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuit
from gpu_runtime import ASSET_DIR, SUBMISSION_DIR


class CircuitManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((SUBMISSION_DIR / "config.yml").read_text())["cryptoface"]
        cls.model = ASSET_DIR / "model"
        cls.graph = cls.model / "server/mega_ag.json"

    def test_client_and_server_use_the_same_manifest(self):
        for role in ("client", "server"):
            with self.subTest(role=role):
                self.assertEqual(circuit.validate_circuit(self.model / role, self.graph, self.cfg), 16)

    def test_missing_or_inconsistent_manifest_stops_the_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "circuit_manifest.json"
            manifest = json.loads(circuit.MANIFEST.read_text())
            with patch.object(circuit, "MANIFEST", path):
                with self.assertRaises(FileNotFoundError):
                    circuit.validate_circuit(self.model / "client", self.graph, self.cfg)
                manifest["circuit"]["input_level"] -= 1
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Circuit manifest"):
                    circuit.validate_circuit(self.model / "server", self.graph, self.cfg)

    def test_parameters_must_match_the_compiled_graph(self):
        with self.assertRaisesRegex(ValueError, "CKKS parameters"):
            circuit.validate_circuit(self.model / "client", self.graph, dict(self.cfg, q_limbs=31))
