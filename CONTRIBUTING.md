# Contributing to `xains`

Contributions are welcome: bug reports, feature requests, documentation, and code. This guide covers how to set up a development environment, run the checks, and open a pull request.

## Ways to contribute

- **Report a bug or request a feature:** open an issue at <https://github.com/ADMAntwerp/xains/issues>. For bugs, a minimal reproducible example helps a lot.
- **Ask a question or seek support:** open an issue with the question label.
- **Contribute code or docs:** fork the repository, make your change on a branch, and open a pull request (see below).

## Development setup

Clone the repository, create a virtual environment, and install the package with its development extras:

```sh
git clone https://github.com/ADMAntwerp/xains.git
cd xains
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The project supports Python 3.11 through 3.14. Optional features live in extras and are not required for the core library: the LLM providers (`anthropic`, `openai`, `local`), the narrativity metrics (`narrativity`, `perplexity-hf`, `perplexity-api`, `textstat`), the display of saliency maps (`image`), `dotenv` and `notebook`. The `dev` extra installs the test, lint and type-check tools and the optional packages the tests use.

## Running the checks

The same checks run in CI. Run them locally before opening a pull request:

```sh
ruff check .
ruff format --check .
mypy src tests
pytest
```

Plain `pytest` deselects the tests marked `live`, which call paid APIs. To run them, set `ANTHROPIC_API_KEY` and `TOGETHER_API_KEY` and run `pytest -m live`. A live test whose key is not set is skipped. Tests that need NLTK data skip when it is missing. Download it with:

```sh
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng cmudict
```

A `.pre-commit-config.yaml` is provided; install the hooks with `pre-commit install` to run formatting and linting automatically on each commit.

## Building the documentation

The documentation in `docs/` is built with Sphinx 9.2, which needs Python 3.13 or later. Install the pinned build environment and build with warnings as errors, as Read the Docs does:

```sh
pip install -r docs/requirements.txt -e .
python -m sphinx -T -n -W --keep-going -b html docs docs/_build/html
```

The quickstart page is executed during the build. It runs offline and needs no API key. To update the pins, edit `docs/requirements.in` and regenerate `docs/requirements.txt` with the `uv pip compile` command in its header.

## Project conventions

A few conventions keep the codebase consistent. Please follow them in contributions:

- The core library depends only on `pydantic`; heavier dependencies belong in optional extras.
- Prefer surgical, focused changes over broad refactors. An abstraction should have at least two concrete implementations before it is introduced.
- Write tests first, and make failures loud rather than silent. New behavior needs tests that pin it.
- The library is synchronous only.
- Design decisions are recorded as Architecture Decision Records in `docs/decisions/`, following the numbered six-section template used by the existing records.
- In prose (docstrings, comments, docs) avoid em-dashes and semicolons.

## Pull requests

1. Create a branch for your change.
2. Make the change with accompanying tests, and keep the diff focused.
3. Add an entry to `CHANGELOG.md` under the `[Unreleased]` section.
4. Ensure the checks above pass.
5. Open a pull request describing what changed and why. Link any related issue.

By contributing, you agree that your contributions are licensed under the project's MIT license.
