"""Opt-in, network-isolated pdfLaTeX usability check for TABVERSE."""

import os
import re
import subprocess
from functools import lru_cache


def _compile(image: str, source: str) -> bool:
    # The fixed shell program runs inside the image. The document arrives on stdin.
    program = """
        command -v pdflatex >/dev/null && command -v timeout >/dev/null || exit 2
        cat >table.tex || exit 2
        timeout -k 2 30 pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error table.tex >/dev/null
        case $? in
            0) test -f table.pdf ;;
            1|124|137) exit 1 ;;
            *) exit 2 ;;
        esac
    """
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--memory=256m",
        "--memory-swap=256m",
        "--pids-limit=32",
        "--cpus=1",
        "--log-driver=none",
        "--tmpfs=/work:rw,noexec,nosuid,nodev,size=32m,mode=1777",
        "--workdir=/work",
        "--env=HOME=/work",
        "--env=TMPDIR=/work",
        "--entrypoint=/bin/sh",
        "-i",
        image,
        "-c",
        program,
    ]
    preamble = "\\documentclass{article}\n\\usepackage{booktabs,multirow}\n\\begin{document}\n"
    document = preamble + source + "\n\\end{document}\n"
    try:
        result = subprocess.run(
            command,
            input=document.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=50,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("TABVERSE could not run its isolated Docker pdfLaTeX compiler") from exc
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"TABVERSE isolated compiler failed to start or stopped unexpectedly (exit {result.returncode})",
        )
    return result.returncode == 0


@lru_cache(maxsize=1)
def _check_image(image: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        image_id_format = "sha256: and 64 lowercase hex digits"
        raise ValueError(f"TABVERSE_TEX_IMAGE must be a locally installed, trusted Docker image ID ({image_id_format})")
    if not _compile(image, r"\begin{tabular}{c}x\end{tabular}"):
        required_tools = "pdfLaTeX, booktabs, multirow and GNU coreutils"
        raise RuntimeError(f"TABVERSE compiler preflight failed. The image needs working {required_tools}.")


def latex_usability(source: str) -> bool | None:
    image = os.environ.get("TABVERSE_TEX_IMAGE")
    if not image:
        return None
    _check_image(image)
    return bool(source) and _compile(image, source)
