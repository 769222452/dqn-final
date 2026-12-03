"""Check the host-Python port retains all delivery integrity behavior."""
import ast
from pathlib import Path
from unittest import TestCase, mock

import finalize_formal_py36 as py36
import test_delivery_scripts as original_tests


class Py36FinalizerTests(TestCase):
    def test_python36_grammar(self):
        source = Path(py36.__file__).read_text(encoding="utf-8")
        ast.parse(source, feature_version=6)

    def test_split_and_hashes(self):
        with mock.patch.object(original_tests, "shard_entries", py36.shard_entries):
            original_tests.DeliveryTests("test_shard_split_and_raw_hashes").test_shard_split_and_raw_hashes()

    def test_complete_delivery_and_failure_retention(self):
        with mock.patch.object(original_tests, "build_delivery", py36.build_delivery):
            original_tests.DeliveryTests("test_full_delivery_preserves_scientific_failures").test_full_delivery_preserves_scientific_failures()
