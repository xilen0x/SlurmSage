import pytest

from slurmsage.ingestion.pipeline import load_documents
from slurmsage.ingestion.sources import SLURM_DOC_URLS

PAGE = (
    "<html><head><title>Slurm Workload Manager - {name}</title></head>"
    '<body><div class="section"><p>{name} docs</p></div></body></html>'
)


def test_loads_one_document_per_url_in_order() -> None:
    pages = {
        "https://slurm.schedmd.com/srun.html": PAGE.format(name="srun"),
        "https://slurm.schedmd.com/sbatch.html": PAGE.format(name="sbatch"),
    }

    docs = load_documents(list(pages), fetch=pages.__getitem__)

    assert [d.title for d in docs] == ["srun", "sbatch"]
    assert docs[0].source_url == "https://slurm.schedmd.com/srun.html"
    assert docs[0].text == "srun docs"


def test_fetch_errors_propagate() -> None:
    def failing_fetch(url: str) -> str:
        raise ConnectionError(url)

    with pytest.raises(ConnectionError):
        load_documents(["https://slurm.schedmd.com/srun.html"], fetch=failing_fetch)


def test_default_sources_are_unique_https_slurm_pages() -> None:
    assert len(SLURM_DOC_URLS) == len(set(SLURM_DOC_URLS))
    assert all(u.startswith("https://slurm.schedmd.com/") for u in SLURM_DOC_URLS)
