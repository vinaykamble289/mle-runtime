# Website and demo

| path | what | published |
|---|---|---|
| `index.html`, `guide.html`, `docs.html`, `faq.html`, `demo.html`, `assets/` | static website | GitHub Pages, by `.github/workflows/pages.yml` on every push to `main` that changes `web/` |
| `demo/` | interactive demo: a local web app that uses the real runtime | no, it runs locally: `python web/demo/app.py` |
| `marketing/` | launch post, social posts, press kit | no, these are drafts for the maintainer |

Preview the static site locally:

```bash
python -m http.server -d web 8000     # http://127.0.0.1:8000
```

Rules for content:

* Every performance number must come from a committed file in `benchmarks/results/`. Name the machine and say
  that the numbers are indicative.
* Feature claims must match `COMPATIBILITY_MATRIX.md` and `features.json`. `tests/test_docs.py` checks the pages for
  broken internal links and stale version strings.
