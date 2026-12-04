# SLURM primer

A short introduction to HPC clusters and SLURM, for readers new to the domain
SlurmSage serves. Every claim links to the section of the official SLURM
documentation it comes from — the same pages SlurmSage indexes.

## The problem SLURM solves

An HPC cluster is many computers (**nodes**) connected together and shared by
many users. Someone has to decide who runs what, where, and when. SLURM is that
workload manager. It has three key functions
([Quick Start](https://slurm.schedmd.com/quickstart.html#overview)):

1. It **allocates** access to compute nodes to users for some duration of time.
2. It **starts, executes and monitors** work on the allocated nodes.
3. It **arbitrates contention** for resources by managing a queue of pending work.

## Core concepts

From the [Slurm architecture](https://slurm.schedmd.com/quickstart.html#arch):

| Concept | Meaning |
|---|---|
| **Node** | One computer in the cluster: the compute resource. |
| **Partition** | A group of nodes that acts as a job queue, with its own constraints (job size limit, time limit, permitted users). |
| **Job** | An allocation of resources assigned to a user for a specified amount of time. |
| **Job step** | A set of (possibly parallel) tasks launched within a job. |

A common convention not covered by these pages: users connect over SSH to a
**login node** and submit work from there to the compute nodes. Heavy
computation does not belong on the login node.

## A typical batch job

Most work is submitted as a script with `sbatch`, which submits a job script for
later execution
([sbatch](https://slurm.schedmd.com/sbatch.html#SECTION_DESCRIPTION)). The
`#SBATCH` lines are the resource request:

```bash
#!/bin/bash
#SBATCH --job-name=my_simulation
#SBATCH --nodes=1               # number of nodes
#SBATCH --ntasks=4              # maximum number of parallel tasks
#SBATCH --mem=16G               # memory per node
#SBATCH --time=02:00:00         # run time limit
#SBATCH --output=result_%j.out  # output file; %j is replaced by the job ID
#SBATCH --gres=gpu:1            # one GPU, only if the job needs it

srun python simulate.py
```

```bash
sbatch job.sh    # prints: Submitted batch job <job ID>
```

The resource request matters:

- [`--time`](https://slurm.schedmd.com/sbatch.html#OPT_time) limits the total
  run time. A limit longer than the partition allows leaves the job PENDING,
  possibly indefinitely.
- [`--mem`](https://slurm.schedmd.com/sbatch.html#OPT_mem) is the memory
  required per node (default unit: mebibytes). Depending on the cluster's
  configuration, a job that exceeds it may be terminated.
- Asking for more than needed usually means waiting longer in the queue.

Other options used above:
[`--ntasks`](https://slurm.schedmd.com/sbatch.html#OPT_ntasks),
[`--output`](https://slurm.schedmd.com/sbatch.html#OPT_output),
[`--gres`](https://slurm.schedmd.com/sbatch.html#OPT_gres).

## Everyday commands

From the [command overview](https://slurm.schedmd.com/quickstart.html#commands):

| Command | Use |
|---|---|
| `sbatch job.sh` | Submit a job script for later execution |
| `squeue -u $USER` | Show your jobs, running and pending |
| `scancel <job ID>` | Cancel a pending or running job |
| `sinfo` | Show the state of partitions and nodes |
| `sacct -j <job ID>` | Show accounting data (time, memory) for active or completed jobs |
| `salloc` | Allocate resources interactively, typically spawning a shell |
| `srun --pty bash` | Run an interactive shell on a compute node ([`--pty`](https://slurm.schedmd.com/srun.html#OPT_pty)) |

## Two common patterns

- **Job arrays** submit many jobs with identical parameters, e.g.
  `--array=1-100`; each one reads its own index from `SLURM_ARRAY_TASK_ID`
  ([Job Array Support](https://slurm.schedmd.com/job_array.html#overview),
  [`--array`](https://slurm.schedmd.com/sbatch.html#OPT_array)).
- **GPUs** are requested as generic resources, e.g. `--gres=gpu:1`
  ([GRES scheduling](https://slurm.schedmd.com/gres.html#Running_Jobs)).

## What SlurmSage can and cannot answer

SlurmSage answers questions like these from the public SLURM documentation,
with citations: "How do I request more memory for my job?", "How can I submit
many similar jobs at once?", "How do I get a GPU for my job?".

It refuses questions that depend on a specific cluster — partition names,
quotas, installed software — because that information is site-specific and not
part of the public SLURM documentation.
