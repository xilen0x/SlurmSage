import pytest

from slurmsage.agent.job_script import check_job_script

VALID = """\
#!/bin/bash
#SBATCH --job-name=train
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --time=1-12:00:00
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:2
#SBATCH -o slurm-%j.out

srun python train.py
"""


def _script(*directives: str) -> str:
    return "#!/bin/bash\n" + "".join(f"#SBATCH {d}\n" for d in directives) + "srun hostname\n"


def test_valid_script_reports_no_problems() -> None:
    assert check_job_script(VALID).startswith("No problems found in 7 #SBATCH directives")


def test_unknown_long_option_is_reported_with_a_suggestion() -> None:
    out = check_job_script(_script("--memory=4G"))

    assert "Line 2: unknown option --memory (did you mean --mem?)" in out
    assert "https://slurm.schedmd.com/sbatch.html#SECTION_OPTIONS" in out


def test_unknown_short_option_is_reported() -> None:
    assert "Line 2: unknown option -Z" in check_job_script(_script("-Z 3"))


@pytest.mark.parametrize("value", ["30", "10:00", "1:00:00", "2-12", "2-12:30", "2-12:30:00", "0"])
def test_documented_time_formats_are_accepted(value: str) -> None:
    assert check_job_script(_script(f"--time={value}")).startswith("No problems found")


@pytest.mark.parametrize("directive", ["--time=2h", "-t 1.5", "--time 1:2:3:4"])
def test_invalid_time_is_reported_with_the_documented_formats(directive: str) -> None:
    out = check_job_script(_script(directive))

    assert "Line 2: invalid --time" in out
    assert '"days-hours:minutes:seconds"' in out
    assert "https://slurm.schedmd.com/sbatch.html#OPT_time" in out


@pytest.mark.parametrize("value", ["4000", "4G", "512M", "0"])
def test_documented_mem_sizes_are_accepted(value: str) -> None:
    assert check_job_script(_script(f"--mem={value}")).startswith("No problems found")


@pytest.mark.parametrize("value", ["4GB", "4.5G", "lots"])
def test_invalid_mem_is_reported(value: str) -> None:
    out = check_job_script(_script(f"--mem={value}"))

    assert "Line 2: invalid --mem" in out
    assert "[K|M|G|T]" in out


@pytest.mark.parametrize("value", ["gpu", "gpu:2", "gpu:a100:2", "gpu:2,shard:1"])
def test_documented_gres_entries_are_accepted(value: str) -> None:
    assert check_job_script(_script(f"--gres={value}")).startswith("No problems found")


@pytest.mark.parametrize("value", ["gpu=2", "gpu:a100:two", "gpu::2"])
def test_invalid_gres_is_reported(value: str) -> None:
    out = check_job_script(_script(f"--gres={value}"))

    assert "Line 2: invalid --gres" in out
    assert '"name[[:type]:count]"' in out


def test_directives_after_the_first_command_are_reported_as_ignored() -> None:
    script = "#!/bin/bash\n#SBATCH -N 1\nmodule load python\n#SBATCH --time=10\n"

    out = check_job_script(script)

    assert "Line 4: ignored" in out
    assert "after the first command (line 3)" in out


def test_text_without_directives_says_so() -> None:
    assert check_job_script("python train.py").startswith("No #SBATCH directives found")


def test_output_stays_compact() -> None:
    script = _script(*["--memory=1"] * 20)

    assert len(check_job_script(script)) < 1500


# --- reordered script ---

MISPLACED = """\
#!/bin/bash
#SBATCH --job-name=train
# load the environment
module load python
#SBATCH --nodes=1
#SBATCH --time=10
srun python train.py
"""


def test_ignored_directives_are_moved_above_the_first_command() -> None:
    out = check_job_script(MISPLACED)

    fixed = out.split("ignored directives moved above the first command:\n", 1)[1]
    assert fixed == (
        "#!/bin/bash\n"
        "#SBATCH --job-name=train\n"
        "# load the environment\n"
        "#SBATCH --nodes=1\n"
        "#SBATCH --time=10\n"
        "module load python\n"
        "srun python train.py"
    )


def test_moved_directives_are_also_checked() -> None:
    script = "#!/bin/bash\nhostname\n#SBATCH --time=2h\n"

    out = check_job_script(script)

    assert "Line 3: ignored" in out
    assert "Line 3: invalid --time '2h'" in out


def test_script_without_misplaced_directives_is_not_reprinted() -> None:
    out = check_job_script("#!/bin/bash\n#SBATCH --time=2h\nhostname\n")

    assert "moved above" not in out


def test_long_script_is_not_reprinted_to_keep_the_output_compact() -> None:
    script = "#!/bin/bash\nhostname\n#SBATCH -N 1\n" + "echo step\n" * 100

    out = check_job_script(script)

    assert "Line 3: ignored" in out
    assert "too long to reprint" in out
    assert "echo step" not in out
