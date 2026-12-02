from slurmsage.domain.models import Document
from slurmsage.ingestion.html_loader import parse_slurm_html

URL = "https://slurm.schedmd.com/sbatch.html"

PAGE = """
<html>
<head><title>Slurm Workload Manager - sbatch</title><script>var x = 1;</script></head>
<body>
<div class="site-masthead"><h2 class="site-nav__title">Navigation</h2><a>Home</a></div>
<div class="section"><div class="container">
<h2>NAME<a class="slurm_link" id="SECTION_NAME" href="#SECTION_NAME"></a></h2>
<p>sbatch - Submit a batch script to Slurm.</p>
<h2>DESCRIPTION<a class="slurm_link" id="SECTION_DESCRIPTION"></a></h2>
<p>sbatch submits a batch script.</p>
<pre>#SBATCH --ntasks=2</pre>
</div></div>
<div class="footer">Last modified 1 January 2026</div>
</body>
</html>
"""


def test_returns_document_with_source_url_and_clean_title() -> None:
    doc = parse_slurm_html(PAGE, URL)

    assert isinstance(doc, Document)
    assert doc.source_url == URL
    assert doc.title == "sbatch"


def test_keeps_section_headings_as_markdown_with_anchor() -> None:
    doc = parse_slurm_html(PAGE, URL)

    assert "## NAME {#SECTION_NAME}" in doc.text
    assert "## DESCRIPTION {#SECTION_DESCRIPTION}" in doc.text
    assert "sbatch - Submit a batch script to Slurm." in doc.text
    assert "#SBATCH --ntasks=2" in doc.text


def test_drops_navigation_scripts_and_footer() -> None:
    doc = parse_slurm_html(PAGE, URL)

    assert "Navigation" not in doc.text
    assert "var x" not in doc.text
    assert "Last modified" not in doc.text


def test_unclosed_and_nested_blocks_are_not_duplicated() -> None:
    page = """<html><body><div class="section">
    <p>First paragraph.
    <p>Second paragraph.
    <dl><dt>--account</dt><dd><p>Charge the account.</p></dd></dl>
    </div></body></html>"""

    doc = parse_slurm_html(page, URL)

    assert doc.text.count("First paragraph.") == 1
    assert doc.text.count("Second paragraph.") == 1
    assert doc.text.count("Charge the account.") == 1


def test_keeps_bare_text_not_wrapped_in_a_block_tag() -> None:
    page = """<html><body><div class="section">
    <h2>NAME<a id="SECTION_NAME"></a></h2>
    sbatch - Submit a batch script to Slurm.
    <p>Option(s) define multiple jobs.
    <pre>line one
  indented line</pre>
    </div></body></html>"""

    doc = parse_slurm_html(page, URL)

    assert doc.text == (
        "## NAME {#SECTION_NAME}\n\n"
        "sbatch - Submit a batch script to Slurm.\n\n"
        "Option(s) define multiple jobs.\n\n"
        "line one\n  indented line"
    )


def test_blank_lines_inside_pre_are_collapsed_so_paragraph_breaks_stay_unambiguous() -> None:
    page = """<html><body><div class="section">
    <pre>$ cat myscript
#!/bin/sh

srun hostname</pre>
    </div></body></html>"""

    doc = parse_slurm_html(page, URL)

    assert doc.text == "$ cat myscript\n#!/bin/sh\nsrun hostname"


def test_anchor_set_as_heading_id_is_kept() -> None:
    page = """<html><body><div class="section">
    <h2 id="overview">Overview<a class="slurm_link" href="#overview"></a></h2>
    <p>Slurm is a cluster manager.</p>
    </div></body></html>"""

    doc = parse_slurm_html(page, URL)

    assert doc.text.startswith("## Overview {#overview}\n\n")


OPTIONS_PAGE = """<html><body><div class="section">
<h2>OPTIONS<a class="slurm_link" id="SECTION_OPTIONS"></a></h2>
<dl compact>
<dt><B>-A</B>, <B>--account</B>=&lt;<I>account</I>&gt;<a id="OPT_account"></a></dt>
<dd>Charge resources used by this job to specified account.</dd>
<dt><B>--acctg-freq</B>=&lt;<I>datatype</I>&gt;<a class="slurm_link" id="OPT_acctg-freq"></a></dt>
<dd>Define the sampling interval.
<dl compact>
<dt><B>task</B><a class="slurm_link" id="OPT_task"></a></dt>
<dd>Sampling interval for task accounting.</dd>
</dl>
</dd>
<dt><B>plain</B></dt>
<dd>A term without an option anchor.</dd>
</dl>
</div></body></html>"""


def test_each_anchored_option_becomes_a_subheading_linked_to_its_anchor() -> None:
    doc = parse_slurm_html(OPTIONS_PAGE, URL)

    assert "### -A, --account=<account> {#OPT_account}" in doc.text
    assert "### --acctg-freq=<datatype> {#OPT_acctg-freq}" in doc.text
    assert doc.text.index("{#OPT_account}") < doc.text.index("Charge resources")


def test_option_values_nested_in_an_option_stay_inside_it() -> None:
    doc = parse_slurm_html(OPTIONS_PAGE, URL)

    assert "{#OPT_task}" not in doc.text
    assert "### task" not in doc.text
    assert "\n\ntask\n\nSampling interval for task accounting." in doc.text


def test_terms_without_an_option_anchor_stay_plain_text() -> None:
    doc = parse_slurm_html(OPTIONS_PAGE, URL)

    assert "### plain" not in doc.text
    assert "\n\nplain\n\nA term without an option anchor." in doc.text


def test_page_without_section_div_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="no content section"):
        parse_slurm_html("<html><body><p>hi</p></body></html>", URL)
