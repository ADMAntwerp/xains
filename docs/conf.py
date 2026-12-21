"""Sphinx configuration for the xains documentation."""

import shutil
from importlib.metadata import version as _pkg_version
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

# -- Project information -----------------------------------------------------
project = "xains"
author = "Mateusz Cedro and David Martens"
copyright = "2026, University of Antwerp"  # noqa: A001 (a Sphinx setting, matches LICENSE)
release = _pkg_version("xains")
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinxcontrib.autodoc_pydantic",
    "myst_nb",  # also loads myst_parser, so do not list both
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
    "sphinxcontrib.bibtex",
]
templates_path = ["_templates"]
# architecture.md holds an older diagram that the site does not use, so it is not built.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "architecture.md"]
nitpicky = True

# -- MyST / MyST-NB ----------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist", "fieldlist", "substitution"]
myst_heading_anchors = 3
# The tutorial notebooks need paid API keys, so nothing is executed by default. A keyless
# page opts in with "mystnb: execution_mode: force" in its front matter (the quickstart).
nb_execution_mode = "off"
nb_execution_raise_on_error = True
nb_output_stderr = "remove"  # drops the tqdm progress bars of the DiCE cells
nb_merge_streams = True

# -- Autodoc / autosummary / napoleon ----------------------------------------
autosummary_generate = True
# Sphinx 9 rewrote autodoc. With the new implementation, autodoc_pydantic 2.2 silently drops the
# methods of pydantic models (for example DatasetSchema.feature), so keep the legacy one.
autodoc_use_legacy_class_based = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
# Show defaults as written, for example DEFAULT_SYSTEM_TEMPLATE, not the whole prompt text.
autodoc_preserve_defaults = True
python_use_unqualified_type_names = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# -- autodoc_pydantic --------------------------------------------------------
autodoc_pydantic_model_show_json = False
autodoc_pydantic_model_show_config_summary = False
autodoc_pydantic_model_show_validator_summary = False
autodoc_pydantic_model_show_validator_members = False
autodoc_pydantic_model_show_field_summary = False  # its links point at defining modules
autodoc_pydantic_model_member_order = "bysource"
autodoc_pydantic_field_list_validators = False

# -- Intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pydantic": ("https://pydantic.dev/docs/validation/latest/", None),
}

# -- Bibliography ------------------------------------------------------------
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"

# -- Mermaid -----------------------------------------------------------------
# The default fixed height of 500px shrinks a diagram to fit, so keep its aspect ratio instead.
# _static/custom.css caps the height.
mermaid_height = "auto"

# -- HTML (Furo) -------------------------------------------------------------
html_theme = "furo"
html_title = f"xains {release}"
html_theme_options = {
    "source_repository": "https://github.com/ADMAntwerp/xains/",
    "source_branch": "master",
    "source_directory": "docs/",
    "navigation_with_keys": True,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Linkcheck ---------------------------------------------------------------
linkcheck_timeout = 15
linkcheck_retries = 2
linkcheck_anchors_ignore_for_url = [r"https://github\.com/.*"]
linkcheck_ignore = [
    # The Read the Docs project does not exist yet. Remove this entry once it is published.
    r"https://xains\.readthedocs\.io.*",
    # ACM DOIs redirect to dl.acm.org, which answers 403 to automated clients.
    r"https://doi\.org/10\.1145/.*",
]

# -- Tutorials: copy the stored-output notebooks into the source tree --------
_TUTORIALS = DOCS / "tutorials" / "generated"
_TUTORIALS.mkdir(parents=True, exist_ok=True)
for _nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
    shutil.copy2(_nb, _TUTORIALS / _nb.name)


# -- View and edit buttons of generated pages --------------------------------
# The tutorial pages are built from these copies and the API pages from stub files that
# autosummary writes, so the default buttons would point at files that are not in the
# repository. Point the tutorials at their notebooks. The API pages link to their code through
# [source], so they get no buttons.
def _source_buttons(app, pagename, templatename, context, doctree):
    repo = html_theme_options["source_repository"].rstrip("/")
    branch = html_theme_options["source_branch"]
    if pagename.startswith("tutorials/generated/"):
        notebook = f"notebooks/{pagename.rsplit('/', 1)[1]}.ipynb"
        context["theme_source_view_link"] = f"{repo}/blob/{branch}/{notebook}"
        context["theme_source_edit_link"] = f"{repo}/edit/{branch}/{notebook}"
    elif pagename.startswith("api/generated/"):
        context["theme_top_of_page_buttons"] = []


def setup(app):
    app.connect("html-page-context", _source_buttons)
