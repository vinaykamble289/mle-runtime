# Workflows

| workflow | trigger | what it does |
|---|---|---|
| `ci.yml` | push to `main` / `dev/**`, pull requests | Python test suite on Linux, macOS and Windows (installed package, not the source tree); native CTest; ASan/UBSan and TSan builds; a 10-minute libFuzzer run; generated-docs drift check |
| `release.yml` | tag `v*` (or manual) | checks the tag against `mle_runtime/_version.py`; builds wheels with cibuildwheel (each wheel is tested) and the sdist; publishes to PyPI with trusted publishing in the protected `pypi` environment. Nothing is uploaded unless every build succeeded |
| `pages.yml` | push to `main` touching `web/` (or manual) | deploys the static website in `web/` to GitHub Pages |

PyPI uploads use OIDC trusted publishing: no API token is stored in the repository.
