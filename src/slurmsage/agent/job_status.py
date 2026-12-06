# ruff: noqa: E501  (verbatim descriptions from the SLURM docs)
"""`explain_job` tool: read pasted `squeue` / `scontrol show job` output and
explain each job's state and, when pending, why.

The explanations are SLURM's own wording, copied from the squeue man page, so
the answer does not depend on what the model remembers. Pure text in, text out.
"""

import fnmatch
import re
from dataclasses import dataclass

REASON_CODES_URL = "https://slurm.schedmd.com/squeue.html#SECTION_JOB-REASON-CODES"
STATE_CODES_URL = "https://slurm.schedmd.com/squeue.html#SECTION_JOB-STATE-CODES"
ALL_REASONS_URL = "https://slurm.schedmd.com/job_reason_codes.html"

# squeue.html, JOB STATE CODES: compact code -> (extended name, description).
STATES: dict[str, tuple[str, str]] = {
    "BF": (
        "BOOT_FAIL",
        "Job terminated due to launch failure, typically due to a hardware failure.",
    ),
    "CA": ("CANCELLED", "Job was explicitly cancelled by the user or system administrator."),
    "CD": ("COMPLETED", "Job has terminated all processes on all nodes with an exit code of zero."),
    "CF": (
        "CONFIGURING",
        "Job has been allocated resources, but are waiting for them to become ready for use.",
    ),
    "CG": (
        "COMPLETING",
        "Job is in the process of completing. Some processes on some nodes may still be active.",
    ),
    "DL": ("DEADLINE", "Job terminated on deadline."),
    "F": ("FAILED", "Job terminated with non-zero exit code or other failure condition."),
    "NF": ("NODE_FAIL", "Job terminated due to failure of one or more allocated nodes."),
    "OOM": ("OUT_OF_MEMORY", "Job experienced out of memory error."),
    "PD": ("PENDING", "Job is awaiting resource allocation."),
    "PR": ("PREEMPTED", "Job terminated due to preemption."),
    "R": ("RUNNING", "Job currently has an allocation."),
    "RD": ("RESV_DEL_HOLD", "Job is being held after requested reservation was deleted."),
    "RF": ("REQUEUE_FED", "Job is being requeued by a federation."),
    "RH": ("REQUEUE_HOLD", "Held job is being requeued."),
    "RQ": ("REQUEUED", "Completing job is being requeued."),
    "RS": ("RESIZING", "Job is about to change size."),
    "RV": ("REVOKED", "Sibling was removed from cluster due to other cluster starting the job."),
    "SI": ("SIGNALING", "Job is being signaled."),
    "SE": ("SPECIAL_EXIT", "The job was requeued in a special state."),
    "SO": ("STAGE_OUT", "Job is staging out files."),
    "ST": ("STOPPED", "Job has an allocation, but execution has been stopped with SIGSTOP signal."),
    "S": (
        "SUSPENDED",
        "Job has an allocation, but execution has been suspended and CPUs have been released for other jobs.",
    ),
    "TO": ("TIMEOUT", "Job terminated upon reaching its time limit."),
}
_CODE_BY_NAME = {name: code for code, (name, _) in STATES.items()}

# squeue.html, JOB REASON CODES. Keys with "*" are documented as families
# (e.g. QOSMax*Limit covers QOSMaxJobsPerUserLimit).
REASONS: dict[str, str] = {
    "AssocGrp*Limit": "The job's association has reached an aggregate limit on some resource.",
    "AssociationJobLimit": "The job's association has reached its maximum job count.",
    "AssocMax*Limit": "The job requests a resource that violates a per-job limit on the requested association.",
    "AssociationResourceLimit": "The job's association has reached some resource limit.",
    "AssociationTimeLimit": "The job's association has reached its time limit.",
    "BadConstraints": "The job's constraints can not be satisfied.",
    "BeginTime": "The job's earliest start time has not yet been reached.",
    "Cleaning": "The job is being requeued and still cleaning up from its previous execution.",
    "Dependency": "This job has a dependency on another job that has not been satisfied.",
    "DependencyNeverSatisfied": "This job has a dependency on another job that will never be satisfied.",
    "InactiveLimit": "The job reached the system InactiveLimit.",
    "InvalidAccount": "The job's account is invalid.",
    "InvalidQOS": "The job's QOS is invalid.",
    "JobHeldAdmin": "The job is held by a system administrator.",
    "JobHeldUser": "The job is held by the user.",
    "JobLaunchFailure": "The job could not be launched. This may be due to a file system problem, invalid program name, etc.",
    "Licenses": "The job is waiting for a license.",
    "NodeDown": "A node required by the job is down.",
    "NonZeroExitCode": "The job terminated with a non-zero exit code.",
    "PartitionCpuLimit": "The number of CPUs required by this job exceeds the number of CPUs configured in its partition, or exceeds the partition's MaxCPUsPerNode limit multiplied by its node count.",
    "PartitionDown": "The partition required by this job is in a DOWN state.",
    "PartitionInactive": "The partition required by this job is in an Inactive state and not able to start jobs.",
    "PartitionNodeLimit": "The number of nodes required by this job is outside of its partition's current limits. Can also indicate that required nodes are DOWN or DRAINED.",
    "PartitionTimeLimit": "The job's time limit exceeds its partition's current time limit.",
    "Priority": "One or more higher priority jobs exist for this partition or advanced reservation.",
    "Prolog": "Its Prolog program is still running.",
    "QOSGrp*Limit": "The job's QOS has reached an aggregate limit on some resource.",
    "QOSJobLimit": "The job's QOS has reached its maximum job count.",
    "QOSMax*Limit": "The job requests a resource that violates a per-job limit on the requested QOS.",
    "QOSResourceLimit": "The job's QOS has reached some resource limit.",
    "QOSTimeLimit": "The job's QOS has reached its time limit.",
    "QOSUsageThreshold": "Required QOS threshold has been breached.",
    "ReqNodeNotAvail": "Some node specifically required by the job is not currently available. The node may currently be in use, reserved for another job, in an advanced reservation, DOWN, DRAINED, or not responding.",
    "Reservation": "The job is waiting its advanced reservation to become available.",
    "Resources": "The job is waiting for resources to become available.",
    "SystemFailure": "Failure of the Slurm system, a file system, the network, etc.",
    "TimeLimit": "The job exhausted its time limit.",
    "WaitingForScheduling": "No reason has been set for this job yet. Waiting for the scheduler to determine the appropriate reason.",
}


@dataclass(frozen=True)
class _Job:
    job_id: str
    state: str  # compact code, e.g. "PD"
    reason: str | None
    nodes: str | None


def explain_job(text: str) -> str:
    """Explain every job found in `text` in a few lines, with sources."""
    jobs = _parse_scontrol(text) or _parse_squeue(text)
    if not jobs:
        return (
            "No job found in the text. Paste the output of `squeue -u $USER` "
            "or `scontrol show job <jobid>`."
        )
    lines = [_explain(job) for job in jobs]
    lines.append(f"Sources: {STATE_CODES_URL} {REASON_CODES_URL}")
    return "\n".join(lines)


def _explain(job: _Job) -> str:
    name, description = STATES.get(job.state, (job.state, "Unknown state."))
    where = f" on {job.nodes}" if job.nodes else ""
    line = f"Job {job.job_id}: {name} ({job.state}){where} — {description}"
    if job.reason:
        line += f" Reason {job.reason}: {_reason(job.reason)}"
    return line


def _reason(code: str) -> str:
    for pattern, description in REASONS.items():
        if fnmatch.fnmatchcase(code, pattern):
            return description
    return f"not in SlurmSage's table; see {ALL_REASONS_URL}"


def _clean_reason(raw: str) -> str | None:
    # "ReqNodeNotAvail, UnavailableNodes:node[01-02]" -> "ReqNodeNotAvail"
    first = re.split(r"[,:\s]", raw.strip("() _"), maxsplit=1)[0]
    return None if first in ("", "None", "(null)") else first


_PAIR = re.compile(r"(\w+)=(\S*)")


def _parse_scontrol(text: str) -> list[_Job]:
    jobs: list[_Job] = []
    # One record per "JobId=" (scontrol separates jobs with blank lines).
    for record in re.split(r"(?=\bJobId=)", text):
        fields = dict(_PAIR.findall(record))
        if "JobId" not in fields or "JobState" not in fields:
            continue
        state = _CODE_BY_NAME.get(fields["JobState"], fields["JobState"])
        nodes = fields.get("NodeList")
        jobs.append(
            _Job(
                job_id=fields["JobId"],
                state=state,
                reason=_clean_reason(fields.get("Reason", "")),
                nodes=nodes if nodes and nodes != "(null)" else None,
            )
        )
    return jobs


def _parse_squeue(text: str) -> list[_Job]:
    lines = [line.split() for line in text.splitlines() if line.strip()]
    header = next((cols for cols in lines if "JOBID" in cols), None)
    if header is None:
        return _parse_squeue_rows(text)
    state_col = next((header.index(c) for c in ("ST", "STATE") if c in header), None)
    if state_col is None:
        return []
    id_col = header.index("JOBID")
    jobs: list[_Job] = []
    for cols in lines:
        if cols is header or len(cols) <= max(id_col, state_col):
            continue
        state = _CODE_BY_NAME.get(cols[state_col], cols[state_col])
        last = " ".join(cols[len(header) - 1 :]) if len(cols) >= len(header) else ""
        is_reason = last.startswith("(")
        jobs.append(
            _Job(
                job_id=cols[id_col],
                state=state,
                reason=_clean_reason(last) if is_reason else None,
                nodes=last if last and not is_reason else None,
            )
        )
    return jobs


# A row of squeue's default format, without its header:
# JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)
_DEFAULT_ROW = re.compile(
    r"^\s*(?P<id>\d[\w\[\]+-]*)\s+\S+\s+\S+\s+\S+\s+(?P<st>[A-Z]{1,3})"
    r"\s+(?:\d+-)?[\d:]+\s+\d+\s+(?P<last>.+?)\s*$"
)


def _parse_squeue_rows(text: str) -> list[_Job]:
    """Fallback for rows pasted without the header line (models drop it)."""
    jobs: list[_Job] = []
    for line in text.splitlines():
        match = _DEFAULT_ROW.match(line)
        if not match or match["st"] not in STATES:
            continue
        last = match["last"]
        is_reason = last.startswith("(")
        jobs.append(
            _Job(
                job_id=match["id"],
                state=match["st"],
                reason=_clean_reason(last) if is_reason else None,
                nodes=None if is_reason else last,
            )
        )
    return jobs
