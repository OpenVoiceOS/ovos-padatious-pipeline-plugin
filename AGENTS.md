# AGENTS.md

`ovos_padatious` is the OVOS pipeline plugin `ovos-padatious-pipeline-plugin` (class `PadatiousPipeline`,
entry point group `opm.pipeline`). It matches utterances to intents with exact templates and one small
numpy network for each intent. The PyPI name is `ovos-padatious`.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_padatious/opm.py` | the pipeline plugin |
| `ovos_padatious/intent_container.py`, `domain_container.py` | the engine |
| `ovos_padatious/padaos.py` | exact-match layer |
| `ovos_padatious/fann.py` | numpy trainer, `FANN_FLO_2.1` files |
| `ovos_padatious/training_manager.py`, `cache_store.py` | training queue and model cache |
| `tests/` | unit tests, `end2end/`, `test_ovoscope_e2e.py` |
| `docs/` | pages; start at `docs/index.md` |

## Test and lint

`build-tests.yml` installs the `test` extra and runs `tests/`.

```bash
uv venv .venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/python -m pytest tests/
```

`ovoscope.yml` also installs `ovoscope` and runs the end-to-end tests.

```bash
uv pip install --python .venv/bin/python --prerelease=allow ovoscope
.venv/bin/python -m pytest tests/test_ovoscope_e2e.py tests/end2end/
```

`lint.yml` runs `ruff check`. Docs check: `python3 docs/check_examples.py`.

## Rules that tests enforce

- `tests/test_training_format.py` fails when the trained model files change. If an old cached model
  is no longer good, raise `TRAINING_FORMAT` in `training_manager.py`. Each device then trains all
  models again. Put the new pair in `KNOWN`.
- `tests/test_spec_tools_floor.py` keeps the `ovos-spec-tools` floor at the release that exports the
  imported names, or higher.
- `tests/test_version_single_source.py` needs `__version__` to come from `version.py`.
- `docs/check_examples.py` compares the tables in the docs with the source.

## Conventions

- Work on a feature branch and open the pull request against `dev`.
- Use conventional commit prefixes. `feat:` is for a change that a user can see.
- Do not edit `ovos_padatious/version.py`. The release workflows write it.
- Use `uv`. Give floor pins that allow prereleases. Declare dependencies in `pyproject.toml` only.
  Do not install a dependency from a git URL.
- Update the README and the page in `docs/` when behaviour changes.
- Start each pull request and issue text with an AI disclosure that names the exact model and says
  that no human reviewed it.

## Traps

- A test or a script that uses the default `cache_dir` writes into the XDG data folder of the user.
  Pass a temporary `cache_dir`, or set `XDG_DATA_HOME` to a temporary folder.
- `tests/test_pipeline.py` passes `~/.local/share/mycroft/intent_cache` as the cache. Set `HOME` to a
  temporary folder before you run it.
- Some tests need the configured `lang` to be `en-US`
  ([issue 116](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/116)).
- `fann.py` seeds its start weights from the training data. Do not replace the seed with an
  unseeded random call.
- `.entity` values are hints for the network, not a closed set of values.
