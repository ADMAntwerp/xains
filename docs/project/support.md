# Support and development

## Questions and bugs

Report bugs and ask questions in the
[GitHub issue tracker](https://github.com/ADMAntwerp/xains/issues). For a bug, include the
`xains` version (`xains.__version__`), the Python version and a minimal example. Leave out
API keys and private data.

## Running the tests

Install the package in editable mode with the `dev` extra, then run `pytest`:

```bash
pip install -e ".[dev]"
pytest
```

Plain `pytest` deselects the tests marked `live`, which call paid APIs. To run them, set the keys
and select the marker:

```bash
export ANTHROPIC_API_KEY=...
export TOGETHER_API_KEY=...
pytest -m live
```

`ANTHROPIC_API_KEY` is used by the Anthropic provider test and `TOGETHER_API_KEY` by the
perplexity API test. A live test whose key is not set is skipped. Tests that need NLTK data
or a Hugging Face model skip when it is not available, for example offline.

## Building the documentation

The documentation is built with Sphinx 9.2, which needs Python 3.13 or later. The pinned
build environment is in `docs/requirements.txt`:

```bash
pip install -r docs/requirements.txt -e .
python -m sphinx -T -n -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser. The {doc}`../getting-started/quickstart` is
executed during the build. It runs offline and needs no API key. The tutorial notebooks are
not executed.

See {doc}`contributing` for the development workflow and the style rules.
