from slurmsage.domain.models import Document
from slurmsage.ingestion.chunker import chunk_document

URL = "https://slurm.schedmd.com/sbatch.html"


def _doc(text: str) -> Document:
    return Document(source_url=URL, title="sbatch", text=text)


def test_splits_by_section_and_links_each_chunk_to_its_anchor() -> None:
    doc = _doc(
        "## NAME {#SECTION_NAME}\n\nsbatch - Submit a batch script.\n\n"
        "## DESCRIPTION {#SECTION_DESCRIPTION}\n\nsbatch submits a script."
    )

    chunks = chunk_document(doc)

    assert [(c.section, c.source_url, c.text) for c in chunks] == [
        ("NAME", f"{URL}#SECTION_NAME", "sbatch - Submit a batch script."),
        ("DESCRIPTION", f"{URL}#SECTION_DESCRIPTION", "sbatch submits a script."),
    ]


def test_text_before_first_heading_uses_the_page_url() -> None:
    chunks = chunk_document(_doc("Intro text.\n\n## NAME {#SECTION_NAME}\n\nName text."))

    assert (chunks[0].section, chunks[0].source_url, chunks[0].text) == ("", URL, "Intro text.")


def test_subsections_are_labelled_with_their_parent_section() -> None:
    doc = _doc("## OPTIONS {#SECTION_OPTIONS}\n\n### Memory {#OPT_mem}\n\nUse --mem.")

    [chunk] = chunk_document(doc)

    assert chunk.section == "OPTIONS > Memory"
    assert chunk.source_url == f"{URL}#OPT_mem"


def test_long_section_is_split_with_one_paragraph_of_overlap() -> None:
    paras = [f"para{i} " + "x" * 40 for i in range(6)]  # ~46 chars each
    doc = _doc("## OPTIONS {#SECTION_OPTIONS}\n\n" + "\n\n".join(paras))

    chunks = chunk_document(doc, max_chars=100)

    assert all(len(c.text) <= 100 for c in chunks)
    assert [c.text.split("\n\n") for c in chunks] == [
        paras[0:2],
        paras[1:3],
        paras[2:4],
        paras[3:5],
        paras[4:6],
    ]


def test_paragraph_larger_than_max_is_kept_whole() -> None:
    script = "#!/bin/bash\n#SBATCH --ntasks=2" + "\nsrun hostname" * 20
    doc = _doc(f"## EXAMPLES {{#SECTION_EXAMPLES}}\n\nShort.\n\n{script}\n\nAfter.")

    chunks = chunk_document(doc, max_chars=100)

    assert script in [c.text for c in chunks]
    assert all("Short." not in c.text or script not in c.text for c in chunks)


def test_embedding_text_prefixes_where_the_chunk_comes_from() -> None:
    [chunk] = chunk_document(_doc("## OPTIONS {#SECTION_OPTIONS}\n\nDefault is 1."))

    assert chunk.embedding_text == "sbatch > OPTIONS\n\nDefault is 1."


def test_content_hash_is_stable_and_changes_when_text_changes() -> None:
    [a] = chunk_document(_doc("## A {#SECTION_A}\n\nSame text."))
    [b] = chunk_document(_doc("## A {#SECTION_A}\n\nSame text."))
    [c] = chunk_document(_doc("## A {#SECTION_A}\n\nOther text."))

    assert a.content_hash == b.content_hash
    assert a.content_hash != c.content_hash


def test_chunk_ids_are_unique_and_stable_across_runs() -> None:
    paras = "\n\n".join(f"p{i} " + "y" * 60 for i in range(5))
    doc = _doc(f"## A {{#SECTION_A}}\n\n{paras}\n\n## B {{#SECTION_B}}\n\n{paras}")

    first = [c.chunk_id for c in chunk_document(doc, max_chars=150)]
    second = [c.chunk_id for c in chunk_document(doc, max_chars=150)]

    assert first == second
    assert len(first) == len(set(first))


def test_sections_without_anchor_still_get_unique_ids() -> None:
    doc = _doc("Intro.\n\n## For Management\n\nManage.\n\n## For Researchers\n\nResearch.")

    chunks = chunk_document(doc)

    assert [c.section for c in chunks] == ["", "For Management", "For Researchers"]
    assert all(c.source_url == URL for c in chunks)
    assert len({c.chunk_id for c in chunks}) == 3


def test_extra_blank_lines_do_not_create_empty_or_padded_paragraphs() -> None:
    [chunk] = chunk_document(_doc("## A {#SECTION_A}\n\n\n\nFirst.\n\n\nSecond.\n"))

    assert chunk.text == "First.\n\nSecond."


def test_man_page_options_are_chunked_one_per_option() -> None:
    from slurmsage.ingestion.html_loader import parse_slurm_html

    page = """<html><head><title>Slurm Workload Manager - sbatch</title></head>
    <body><div class="section">
    <h2>OPTIONS<a id="SECTION_OPTIONS"></a></h2>
    <dl>
    <dt><B>-n</B>, <B>--ntasks</B>=&lt;<I>number</I>&gt;<a id="OPT_ntasks"></a></dt>
    <dd>Advises Slurm about the number of tasks.</dd>
    <dt><B>-p</B>, <B>--partition</B>=&lt;<I>partition_names</I>&gt;<a id="OPT_partition"></a></dt>
    <dd>Request a specific partition.</dd>
    </dl>
    </div></body></html>"""
    url = "https://slurm.schedmd.com/sbatch.html"

    chunks = chunk_document(parse_slurm_html(page, url))

    assert [(c.source_url, c.section, c.text) for c in chunks] == [
        (
            f"{url}#OPT_ntasks",
            "OPTIONS > -n, --ntasks=<number>",
            "Advises Slurm about the number of tasks.",
        ),
        (
            f"{url}#OPT_partition",
            "OPTIONS > -p, --partition=<partition_names>",
            "Request a specific partition.",
        ),
    ]


def test_empty_sections_produce_no_chunks() -> None:
    doc = _doc("## SEE ALSO {#SECTION_SEE_ALSO}\n\n## NAME {#SECTION_NAME}\n\nName.")

    assert [c.section for c in chunk_document(doc)] == ["NAME"]
