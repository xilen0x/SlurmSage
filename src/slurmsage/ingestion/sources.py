"""Default corpus: public SLURM documentation pages most relevant to HPC users."""

_BASE = "https://slurm.schedmd.com/"
_PAGES = [
    "quickstart",
    "sbatch",
    "srun",
    "salloc",
    "squeue",
    "scancel",
    "sinfo",
    "sacct",
    "scontrol",
    "job_array",
    "heterogeneous_jobs",
    "gres",
    "job_exit_code",
    "cpu_management",
    "mpi_guide",
    "faq",
]

SLURM_DOC_URLS: list[str] = [f"{_BASE}{page}.html" for page in _PAGES]
