from slurmsage.agent.job_status import REASON_CODES_URL, STATE_CODES_URL, explain_job

SQUEUE = """\
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
             12345       gpu    train    alice PD       0:00      2 (Priority)
             12346       gpu    train    alice PD       0:00      1 (QOSMaxJobsPerUserLimit)
             12347     batch     prep    alice  R      12:03      1 node017
"""

SCONTROL = """\
JobId=4242 JobName=sim
   UserId=bob(1001) GroupId=bob(1001) MCS_label=N/A
   Priority=1 Nice=0 Account=phys QOS=normal
   JobState=PENDING Reason=ReqNodeNotAvail,_UnavailableNodes:node[01-02] Dependency=(null)
   RunTime=00:00:00 TimeLimit=1-00:00:00 TimeMin=N/A
"""


def test_squeue_pending_job_explains_state_and_reason_with_sources() -> None:
    out = explain_job(SQUEUE)

    assert "Job 12345: PENDING (PD)" in out
    assert "Job is awaiting resource allocation." in out
    assert "Reason Priority: One or more higher priority jobs exist" in out
    assert REASON_CODES_URL in out
    assert STATE_CODES_URL in out


def test_wildcard_reason_codes_match_their_documented_family() -> None:
    out = explain_job(SQUEUE)

    # Documented as "QOSMax*Limit".
    assert "Reason QOSMaxJobsPerUserLimit: The job requests a resource that violates" in out


def test_running_job_has_no_reason_and_shows_its_nodes() -> None:
    out = explain_job(SQUEUE)

    assert "Job 12347: RUNNING (R) on node017" in out
    assert "Job 12347: RUNNING (R) on node017 — Job currently has an allocation." in out


def test_scontrol_output_is_parsed_from_key_value_pairs() -> None:
    out = explain_job(SCONTROL)

    assert "Job 4242: PENDING (PD)" in out
    assert "Reason ReqNodeNotAvail: Some node specifically required by the job" in out


def test_unknown_reason_points_to_the_full_reason_list() -> None:
    out = explain_job("JobId=7 JobState=PENDING Reason=SomethingNew")

    assert "Reason SomethingNew: not in SlurmSage's table" in out
    assert "https://slurm.schedmd.com/job_reason_codes.html" in out


def test_text_without_jobs_asks_for_squeue_or_scontrol_output() -> None:
    out = explain_job("my job does not start, why?")

    assert out.startswith("No job found")
    assert "scontrol show job" in out


def test_output_stays_compact() -> None:
    # Tool output is fed back into the model's prompt: on CPU every character
    # costs prefill time.
    assert len(explain_job(SQUEUE)) < 1200


# Seen live: the model passed the squeue row without its header line.
def test_squeue_row_without_header_is_still_recognized() -> None:
    row = "12346       gpu    train    alice PD       0:00      1 (QOSMaxJobsPerUserLimit)"

    out = explain_job(row)

    assert "Job 12346: PENDING (PD)" in out
    assert "Reason QOSMaxJobsPerUserLimit:" in out


def test_headerless_running_row_shows_its_nodes() -> None:
    out = explain_job("  777_3  batch  prep  bob  R  1-02:03:04  2  node[01-02]")

    assert "Job 777_3: RUNNING (R) on node[01-02]" in out
