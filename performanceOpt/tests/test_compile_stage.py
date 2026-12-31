"""Check staging behavior without loading the vendor SDK."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CompileStageTest(unittest.TestCase):
    def test_retry_and_publish(self):
        script = Path(__file__).resolve().parents[1] / "scripts/kplm_compile.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "decode_0"
            graph.mkdir()
            (graph / "ep.json").write_text("{}")
            (graph / "weight_info.json").write_text('{"graphs":{"single":{}}}')
            (root / "manifest.json").write_text(json.dumps({
                "soc": "Kirin9030", "synthetic": True, "backend": "cann",
                "graphs": [{"name": "decode_0", "epair": "decode_0/ep.json"}],
            }))
            binary = root / "cann_lm_compile"
            binary.write_text("""#!/bin/sh
set -eu
test "$SOC_VERSION" = Kirin9030
test "$GE_EXTERNAL_WEIGHT" = 2
test "$1" = single.json && test -f "$1" || exit 8
test ! -e onlinec
echo stub > onlinec
test "$MODE" != fail || exit 7
test "$MODE" != empty || exit 0
mkdir "$(dirname "$3")/weight"
echo external > "$(dirname "$3")/weight/test.bin"
mv onlinec "$3.omc"
""")
            binary.chmod(0o700)
            (root / "onlinec").write_text("stale")

            def run(mode):
                return subprocess.run(
                    [sys.executable, script, root, "--graph", "decode_0"],
                    cwd=root, capture_output=True, text=True,
                    env=dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], MODE=mode),
                )

            out = graph / "compiled"
            for mode in ("fail", "empty"):
                self.assertNotEqual(run(mode).returncode, 0)
                self.assertFalse(out.exists())
                self.assertEqual(list(graph.glob(".ge-*")), [])
            result = run("ok")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((out / "model.omc").read_text().strip(), "stub")
            self.assertEqual((out / "weight/test.bin").read_text().strip(), "external")
            self.assertEqual((root / "onlinec").read_text(), "stale")
            self.assertIn("refusing to overwrite", run("ok").stderr)


if __name__ == "__main__":
    unittest.main()
