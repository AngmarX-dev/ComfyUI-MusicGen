"""Offline tests that do not require ComfyUI, PyTorch, or model weights."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SourceSyntaxTests(unittest.TestCase):
    def test_custom_node_source_compiles(self):
        source = (ROOT / "__init__.py").read_text(encoding="utf-8")
        compile(source, str(ROOT / "__init__.py"), "exec")

    def test_node_mapping_is_declared(self):
        source = (ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("NODE_CLASS_MAPPINGS", source)
        self.assertIn("NODE_DISPLAY_NAME_MAPPINGS", source)


if __name__ == "__main__":
    unittest.main()
