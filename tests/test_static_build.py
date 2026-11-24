import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_static_site_has_everything_the_page_loads(tmp_path):
    spec = importlib.util.spec_from_file_location("build_static", ROOT / "scripts" / "build_static.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "site"
    mod.build(out, ROOT / "model", n_demos=2)
    index = (out / "index.html").read_text()
    assert 'data-mode="static"' in index
    for rel in ["model/galaxy_brain.onnx", "static/js/classifier.js", "static/js/display.js",
                "static/js/source.js", "static/js/sketchpad.js", "static/style.css",
                "static/data/meta.json", "static/data/galaxy-images.json", ".nojekyll"]:
        assert (out / rel).is_file(), rel
    demos = json.loads((out / "static/data/demos.json").read_text())
    assert len(demos) == 2 and len(demos[0]["dense"]) == 4
    for entries in json.loads((out / "static/data/galaxy-images.json").read_text()).values():
        for e in entries:
            assert (out / e["url"]).is_file()
