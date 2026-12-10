"""Generated documentation and the feature manifest must match the code."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_operator_docs_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_operator_docs.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_feature_manifest_is_consistent():
    from mle_runtime.exporters.base import adapters
    from mle_runtime.exporters.sklearn_exporter import supported_types
    from mle_runtime.ops.registry import all_schemas
    import mle_runtime as mle
    man = json.loads((ROOT / "features.json").read_text(encoding="utf-8"))
    assert man["version"] == mle.__version__
    allowed = {"verified", "partially_implemented", "unverified", "unsupported", "planned", "experimental"}
    for f in man["features"]:
        assert f["status"] in allowed, f
        if f["status"] == "verified":
            assert f.get("evidence"), f"verified feature without evidence: {f['id']}"
            for ev in f["evidence"]:
                assert (ROOT / ev.split("::")[0]).exists(), ev
    assert sorted(man["operators"]) == sorted(all_schemas())
    assert set(man["sklearn_types"]) == set(supported_types())
    assert set(man["adapters"]) == set(adapters())


def test_version_sources_agree():
    import re
    import mle_runtime as mle
    assert (ROOT / "cpp_core" / "VERSION").read_text().strip() == mle.__version__
    hpp = (ROOT / "cpp_core" / "include" / "mle" / "runtime.hpp").read_text(encoding="utf-8")
    assert re.search(r'kVersion = "([^"]+)"', hpp).group(1) == mle.__version__
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^version: \"?([^\"\n]+)", cff, re.M).group(1) == mle.__version__


def test_quickstart_example_runs(tmp_path):
    import os
    import pytest
    pytest.importorskip("sklearn")
    pytest.importorskip("cryptography")
    import mle_runtime
    env = dict(os.environ)  # make the child import the same mle_runtime as this process
    pkg_parent = str(Path(mle_runtime.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [pkg_parent, env.get("PYTHONPATH")]))
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "quickstart.py")], capture_output=True, text=True,
                       cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stderr
    assert "parity passed: True" in r.stdout


def test_website_links_and_versions():
    import re
    import mle_runtime as mle
    web = ROOT / "web"
    pages = sorted(web.glob("*.html"))
    assert {p.name for p in pages} >= {"index.html", "guide.html", "docs.html", "faq.html", "demo.html"}
    ids = {p.name: set(re.findall(r'\bid="([^"]+)"', p.read_text(encoding="utf-8"))) for p in pages}
    for p in pages:
        text = p.read_text(encoding="utf-8")
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            target, _, anchor = href.partition("#")
            target = target or p.name
            assert (web / target).exists(), f"{p.name}: broken link {href}"
            if anchor and target.endswith(".html"):
                assert anchor in ids[target], f"{p.name}: missing anchor {href}"
        for v in re.findall(r"\b3\.\d+\.\d+(?:a|b|rc)\d+\b", text):
            assert v == mle.__version__, f"{p.name}: stale version {v}"


def test_demo_backend(monkeypatch):
    import importlib.util
    import pytest
    pytest.importorskip("sklearn")
    spec = importlib.util.spec_from_file_location("mle_demo_app", ROOT / "web" / "demo" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    try:
        app.build_samples()
        assert set(app.MODELS) == {"iris", "cancer", "diabetes"}
        assert all(m["parity"] for m in app.MODELS.values())
        r = app.api_predict({"model": "iris", "rows": "5.1,3.5,1.4,0.2\n6.7,3.0,5.2,2.3", "method": "predict_proba"})
        assert r["max_abs_diff"] < 1e-9 and len(r["output"]) == 2
        r = app.api_predict({"model": "diabetes", "rows": ",".join(["0.01"] * 10)})
        assert r["max_abs_diff"] < 1e-9
        assert app.api_inspect({"model": "cancer"})["validate"]["valid"]
        size = app.MODELS["iris"]["path"].stat().st_size
        for off in (0, 60, size // 2, size - 1):
            assert app.api_tamper({"model": "iris", "offset": off})["rejected"]
        assert app.api_benchmark({"model": "iris", "batch": 4})["mle"]["batch_size"] == 4
        with pytest.raises(Exception):
            app.api_upload(b"MLE3 not really a model", "x.mle")
        with pytest.raises(ValueError):
            app.parse_rows("1,2\n3")
    finally:
        import shutil
        shutil.rmtree(app.WORKDIR, ignore_errors=True)
