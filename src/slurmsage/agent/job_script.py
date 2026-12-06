"""`check_job_script` tool: catch common mistakes in an sbatch script's
`#SBATCH` directives before the user submits it.

Every rule comes from the sbatch man page (https://slurm.schedmd.com/sbatch.html):
the option list, the `--time` formats, the `--mem` units and the `--gres`
syntax. It only reports what it can tell from the text; whether a partition or
GPU type exists depends on the cluster. Pure text in, text out.
"""

import difflib
import re

SBATCH_URL = "https://slurm.schedmd.com/sbatch.html"
_MAX_ISSUES = 10
# Reprinting a long script would cost the model minutes of reading on a CPU.
_MAX_REPRINT_LINES = 60

# Long option -> short form, extracted from the OPT_* entries of sbatch.html.
OPTIONS: dict[str, str | None] = {
    "account": "A", "acctg-freq": None, "array": "a", "batch": None, "bb": None,
    "bbf": None, "begin": "b", "chdir": "D", "cluster-constraint": None,
    "clusters": "M", "comment": None, "consolidate-segments": None,
    "constraint": "C", "container": None, "container-id": None, "contiguous": None,
    "core-spec": "S", "cores-per-socket": None, "cpu-freq": None,
    "cpus-per-gpu": None, "cpus-per-task": "c", "deadline": None,
    "delay-boot": None, "dependency": "d", "distribution": "m", "error": "e",
    "exclude": "x", "exclusive": None, "export": None, "export-file": None,
    "extra": None, "extra-node-info": "B", "get-user-env": None, "gid": None,
    "gpu-bind": None, "gpu-freq": None, "gpus": "G", "gpus-per-node": None,
    "gpus-per-socket": None, "gpus-per-task": None, "gres": None,
    "gres-flags": None, "help": "h", "hint": None, "hold": "H",
    "ignore-pbs": None, "input": "i", "job-name": "J", "kill-on-invalid-dep": None,
    "kv": None, "layout": None, "licenses": "L", "mail-type": None,
    "mail-user": None, "max-pids": None, "mcs-label": None, "mem": None,
    "mem-bind": None, "mem-per-cpu": None, "mem-per-gpu": None, "mem-update": None,
    "mincpus": None, "network": None, "nice": None, "no-kill": "k",
    "no-requeue": None, "nodefile": "F", "nodelist": "w", "nodes": "N",
    "ntasks": "n", "ntasks-per-core": None, "ntasks-per-gpu": None,
    "ntasks-per-node": None, "ntasks-per-socket": None, "oom-kill-step": None,
    "open-mode": None, "output": "o", "overcommit": "O", "oversubscribe": "s",
    "parsable": None, "partition": "p", "prefer": None, "priority": None,
    "profile": None, "propagate": None, "qos": "q", "quiet": "Q", "reboot": None,
    "relay-io": None, "requeue": None, "reservation": None, "resources": None,
    "resv-ports": None, "runtime": None, "segment": None, "signal": None,
    "sockets-per-node": None, "spread-job": None, "spread-segments": None,
    "stepmgr": None, "switches": None, "test-only": None, "thread-spec": None,
    "threads-per-core": None, "time": "t", "time-min": None, "tmp": None,
    "tres-bind": None, "tres-per-task": None, "uid": None, "usage": None,
    "use-min-nodes": None, "user": None, "verbose": "v", "version": "V",
    "wait": "W", "wait-all-nodes": None, "wckey": None, "wrap": None,
}  # fmt: skip
_LONG_BY_SHORT = {short: long for long, short in OPTIONS.items() if short}

# "minutes", "minutes:seconds", "hours:minutes:seconds", "days-hours",
# "days-hours:minutes" and "days-hours:minutes:seconds".
_TIME = re.compile(r"\d+(:\d+){0,2}|\d+-\d+(:\d+){0,2}")
_TIME_HELP = (
    'use "minutes", "minutes:seconds", "hours:minutes:seconds", "days-hours", '
    '"days-hours:minutes" or "days-hours:minutes:seconds"'
)
# Not in the formats list, but SLURM accepts them as "no limit"; flagging them
# would be a false alarm.
_UNLIMITED = {"UNLIMITED", "INFINITE"}

_MEM = re.compile(r"\d+[KMGT]?", re.IGNORECASE)
_MEM_HELP = "a number in mebibytes, or with a unit suffix [K|M|G|T], e.g. 16G"

_GRES_NAME = re.compile(r"[A-Za-z][\w.-]*")
_GRES_HELP = 'each comma-separated entry is "name[[:type]:count]", e.g. gpu:a100:2'


def check_job_script(script: str) -> str:
    """List the problems found in `script`'s directives, one line each.

    If some directives come after the first command, the script is also
    reprinted with them moved up, so the fix does not depend on the model
    rewriting it correctly.
    """
    lines = script.splitlines()
    issues: list[str] = []
    directives = 0
    first_command: int | None = None
    misplaced: list[int] = []
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#SBATCH"):
            directives += 1
            if first_command is not None:
                misplaced.append(number)
                issues.append(
                    f"Line {number}: ignored — #SBATCH directives after the first command "
                    f"(line {first_command}) are not processed. {SBATCH_URL}#SECTION_DESCRIPTION"
                )
            issues.extend(f"Line {number}: {issue}" for issue in _check_directive(stripped))
        elif stripped and not stripped.startswith("#") and first_command is None:
            first_command = number

    if directives == 0:
        return (
            "No #SBATCH directives found. Paste the whole job script, including its #SBATCH lines."
        )
    if not issues:
        return (
            f"No problems found in {directives} #SBATCH directives "
            "(checked: option names, --time, --mem, --gres, directive placement)."
        )
    shown = issues[:_MAX_ISSUES]
    if len(issues) > _MAX_ISSUES:
        shown.append(f"... and {len(issues) - _MAX_ISSUES} more.")
    if misplaced and first_command is not None:
        shown.append(_reordered(lines, first_command, misplaced))
    return "\n".join(shown)


def _reordered(lines: list[str], first_command: int, misplaced: list[int]) -> str:
    """The script with the misplaced directives moved just above the first
    command; every other line keeps its place."""
    if len(lines) > _MAX_REPRINT_LINES:
        return "The script is too long to reprint: move those lines above the first command."
    moved = [lines[n - 1] for n in misplaced]
    kept = [line for n, line in enumerate(lines, start=1) if n not in misplaced]
    at = first_command - 1  # no misplaced line comes before the first command
    fixed = kept[:at] + moved + kept[at:]
    return "Script with the ignored directives moved above the first command:\n" + "\n".join(fixed)


def _check_directive(directive: str) -> list[str]:
    # "#SBATCH --time=10  # two hours" -> ["--time=10"]
    tokens = directive.removeprefix("#SBATCH").split(" #", 1)[0].split()
    issues: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if not token.startswith("-"):
            continue
        name, value = _split_option(token)
        if value is None and i < len(tokens) and not tokens[i].startswith("-"):
            value = tokens[i]
            i += 1
        if name is None:
            issues.append(
                f"unknown option {token.split('=', 1)[0]}{_suggest(token)}. "
                f"{SBATCH_URL}#SECTION_OPTIONS"
            )
            continue
        if value is not None and (problem := _check_value(name, value)):
            issues.append(problem)
    return issues


def _split_option(token: str) -> tuple[str | None, str | None]:
    """Return the long option name (None if unknown) and an attached value."""
    if token.startswith("--"):
        name, _, value = token[2:].partition("=")
        return (name if name in OPTIONS else None), (value or None)
    long = _LONG_BY_SHORT.get(token[1:2])
    return long, (token[2:].lstrip("=") or None)


def _suggest(token: str) -> str:
    name = token.lstrip("-").split("=", 1)[0]
    close = difflib.get_close_matches(name, OPTIONS, n=1)
    return f" (did you mean --{close[0]}?)" if close else ""


def _check_value(option: str, value: str) -> str | None:
    if option == "time" and not (_TIME.fullmatch(value) or value.upper() in _UNLIMITED):
        return f"invalid --time {value!r}: {_TIME_HELP}. {SBATCH_URL}#OPT_time"
    if option == "mem" and not _MEM.fullmatch(value):
        return f"invalid --mem {value!r}: {_MEM_HELP}. {SBATCH_URL}#OPT_mem"
    if option == "gres" and not all(_valid_gres(entry) for entry in value.split(",")):
        return f"invalid --gres {value!r}: {_GRES_HELP}. {SBATCH_URL}#OPT_gres"
    return None


def _valid_gres(entry: str) -> bool:
    parts = entry.split(":")
    if not _GRES_NAME.fullmatch(parts[0]) or len(parts) > 3 or "" in parts:
        return False
    if len(parts) == 3:
        return parts[2].isdigit()
    return True  # "gpu" or "gpu:2" (count) or "gpu:a100" (type)
