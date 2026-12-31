"""Compile one exported graph at a time in its vendor environment."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--ddk", type=Path)
    parser.add_argument("--embed-weights", action="store_true",
                        help="Request a self-contained CANN graph (small graphs only)")
    args = parser.parse_args()
    root = args.folder.resolve()
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    graph = next((g for g in manifest["graphs"] if g["name"] == args.graph), None)
    if not graph:
        parser.error("graph missing from manifest")
    soc = manifest["soc"]
    print("target", soc, "synthetic", manifest["synthetic"], flush=True)
    if manifest["backend"] == "cann":
        binary = shutil.which("cann_lm_compile")
        if not binary:
            parser.error("cann_lm_compile missing from PATH")
        ep = root / graph["epair"]
        output = ep.parent / "compiled"
        if output.exists():
            parser.error(f"refusing to overwrite {output}")
        # GE emits 'onlinec' in cwd. Keep it private to this invocation.
        with tempfile.TemporaryDirectory(dir=ep.parent, prefix=".ge-") as tmp:
            stage = Path(tmp) / "compiled"
            stage.mkdir()
            # Relative names keep temporary host paths out of mobile artifacts.
            prefix = Path("compiled/model")
            # The loader searches the *entire* path for "decode"/"prefill".
            # Single-graph exports always use graphs.single, even in decode_0/.
            index = ep.parent / "weight_info.json"
            model = ep
            if set(json.loads(index.read_text()).get("graphs", {})) == {"single"}:
                model = Path("single.json")
                (Path(tmp) / model).symlink_to(ep)
            env = dict(os.environ, SOC_VERSION=soc, GE_EXTERNAL_WEIGHT="2")
            if args.embed_weights:
                env["GE_EXTERNAL_WEIGHT"] = "0"
                env.pop("GE_MOBILE_WEIGHT_SHARE_OPS", None)
            subprocess.run(
                [binary, model, index, prefix],
                cwd=tmp,
                env=env,
                check=True,
            )
            artifact = Path(tmp) / prefix.with_suffix(".omc")
            if not artifact.is_file() or not artifact.stat().st_size:
                raise RuntimeError("missing OMC")
            stage.rename(output)
        print(output / artifact.name)
    elif manifest["backend"] == "mobi":
        if args.embed_weights:
            parser.error("--embed-weights is for the CANN backend")
        if not args.ddk or not (args.ddk / "tools/tools_omg/omg").is_file():
            parser.error("supply --ddk containing tools/tools_omg/omg")
        from external_weights import compile_external

        def save():
            path.write_text(json.dumps(manifest, indent=2) + "\n")

        compile_external(
            SimpleNamespace(
                output=root,
                manifest={"graphs": [graph]},
                save=save,
                args=SimpleNamespace(ddk=args.ddk.resolve(), platform=soc.lower()),
            )
        )
    else:
        parser.error("invalid backend")


if __name__ == "__main__":
    main()
