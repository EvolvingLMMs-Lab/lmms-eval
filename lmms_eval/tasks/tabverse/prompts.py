"""Build requests from the pinned TABVERSE authors' inference templates.

Ahsan, Ahmad, Hee, Lee and Nakov describe the prompts in Appendix C of
https://arxiv.org/abs/2606.09578v1 (https://creativecommons.org/licenses/by/4.0/).
Their executable requests differ from that appendix. This adapter reads the
literal templates from the identified source files as data and interpolates
fields from the public Parquet release. No upstream program is executed.
"""

import ast
import hashlib
import os
from functools import lru_cache
from pathlib import Path

from datasets import DownloadConfig, DownloadManager

_REVISION = "a462d8bc530baccc5e2cc8512f3530bd640c0cd8"
_BASE_URL = f"https://raw.githubusercontent.com/mbzuai-nlp/TABVERSE/{_REVISION}/src"
_SHA256 = {
    "vlm.py": "e56352dacfc34bfa10da007a4875a83722465a37a475de6ccd032fac188fb7a2",
    "vlm_text.py": "4ea4eb167f77e1d314cbe130bf815d47f4939277d4b4747dfcec3c819b537559",
    "llm.py": "edc3278ee865483f2eb8c44fead878af2fceabb5c03806f80cee8819ef45c315",
    "gen.py": "3e4f904cefbb6e5d4ae855c348ab8c30ed09422f2c64b796bb74ca2467355f15",
}
_RUNNERS = {"image": "vlm.py", "vlm_text": "vlm_text.py", "llm_text": "llm.py"}
_FORMATS = {"html", "latex", "markdown"}


def _text_separator(tree, table_variable):
    """Extract the literal between the prompt and table in a verified f-string."""
    for node in ast.walk(tree):
        match node:
            case ast.JoinedStr(
                values=[
                    ast.FormattedValue(value=ast.Name(id="prompt")),
                    ast.Constant(value=separator),
                    ast.FormattedValue(value=ast.Name(id=name)),
                ],
            ) if name == table_variable:
                return separator
    raise ValueError("Missing TABVERSE text-input separator")


@lru_cache(maxsize=8)
def _templates(filename, checkout):
    if checkout:
        path = Path(checkout) / "src" / filename
    else:
        # Immutable URLs allow the datasets cache to serve repeat/offline runs without an ETag request.
        manager = DownloadManager(download_config=DownloadConfig(use_etag=False, token=False))
        path = Path(manager.download(f"{_BASE_URL}/{filename}"))
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SHA256[filename]:
        raise ValueError(f"TABVERSE template checksum mismatch for {filename} at revision {_REVISION}")
    tree = ast.parse(source)
    names = {"SYSTEM_PROMPT", "GEN_PROMPTS", "TASK_PROMPT_BINARY", "TASK_PROMPT_GENERAL", "TASK_PROMPTS_SUC"}
    templates = {}
    for statement in tree.body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if name in names:
                templates[name] = ast.literal_eval(value)
    if filename in {"vlm_text.py", "llm.py"}:
        templates["separator"] = _text_separator(tree, "table_text" if filename == "vlm_text.py" else "table")
    return templates


def _suc_prompt(doc, template, subtask):
    if subtask == "reverse_lookup":
        row, col = doc["reverse_lookup_indices"].split("|")
        return template.format(reverse_lookup_row=row, reverse_lookup_col=col)
    return template.format_map(doc)


def build_prompt(doc, family, modality, source_format, subtask=None, target_format=None):
    """Return the system message and user text. Image content belongs before user text."""
    if source_format not in _FORMATS or modality not in _RUNNERS or family not in {"qa", "suc", "sr"}:
        raise ValueError(f"Invalid TABVERSE request: {family=}, {modality=}, {source_format=}")
    if family == "sr" and (modality != "image" or target_format not in _FORMATS):
        raise ValueError("TABVERSE reconstruction requires an image and a target format")
    filename = "gen.py" if family == "sr" else _RUNNERS[modality]
    templates = _templates(filename, os.environ.get("TABVERSE_PROMPT_DIR"))
    if family == "qa":
        binary = doc["dataset"].lower() in {"feverous", "tabfact"}
        user = templates["TASK_PROMPT_BINARY" if binary else "TASK_PROMPT_GENERAL"].format(query=doc["query"])
    elif family == "suc":
        user = _suc_prompt(doc, templates["TASK_PROMPTS_SUC"][subtask], subtask)
    else:
        user = templates["GEN_PROMPTS"][target_format]
    if modality != "image":
        user += templates["separator"] + doc[f"{source_format}_code"]
    return templates["SYSTEM_PROMPT"], user
