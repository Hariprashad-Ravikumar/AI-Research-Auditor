from research_auditor.ingest.arxiv import parse_html
from research_auditor.passages import Paper, Passage
from research_auditor.quantities import check

HTML = """<html><body><article class="ltx_document">
<div class="ltx_abstract"><h6 class="ltx_title">Abstract</h6><p class="ltx_p">We find
<math alttext="g_{A}=1.246(28)" class="ltx_Math"><mi>g</mi></math>.</p></div>
<section class="ltx_section" id="S1"><h2 class="ltx_title"><span class="ltx_tag">1 </span>Results</h2>
<div class="ltx_para" id="S1.p1"><p class="ltx_p">The radius is <math alttext="0.84(2)" class="ltx_Math"></math> fm
<cite class="ltx_cite">[<a>12</a>]</cite>.<span class="ltx_note">hidden footnote</span></p>
<table class="ltx_equation" id="S1.E1"><tr><td><math alttext="E^{2}=m^{2}+p^{2}"></math></td></tr></table></div>
<figure class="ltx_table" id="S1.T1"><figcaption>Table 1: Ensembles.</figcaption>
<table class="ltx_tabular"><tr><th>ID</th><th><math alttext="a"></math> [fm]</th><th>Lat</th></tr>
<tr><td rowspan="2">A</td><td>0.0871(6)</td><td>x</td></tr><tr><td>0.0570(1)</td><td>y</td></tr></table></figure>
</section><section class="ltx_bibliography"><div class="ltx_para" id="bib.p1">Not to be indexed.</div>
</section></article></body></html>"""
PAPER = Paper("2401.00001", "v1", "T", ["A B"], "cc-by", "https://arxiv.org/html/2401.00001v1")


def test_structure():
    ps = {p.anchor: p for p in parse_html(HTML, PAPER)}
    assert set(ps) == {"abstract", "S1.p1", "S1.T1"}
    assert ps["abstract"].text == "We find g_A = 1.246(28)."
    assert "0.84(2) fm [12]." in ps["S1.p1"].text
    assert "E^2 = m^2+p^2" in ps["S1.p1"].text
    assert "footnote" not in ps["S1.p1"].text
    assert ps["S1.p1"].section_title.endswith("Results")


def test_table_cells_carry_headers_and_spans():
    t = next(p for p in parse_html(HTML, PAPER) if p.kind == "table")
    a, b = t.row_spans[2]
    assert t.text[a:b] == "ID: A; a [fm]: 0.0570(1); Lat: y."
    assert check("0.0570(1)", t.text)[0].ok


def test_roundtrip():
    for p in parse_html(HTML, PAPER):
        assert Passage.from_json(p.to_json()) == p


def test_long_paragraphs_split_without_losing_text():
    body = " ".join(f"Sentence number {i} has a few plain words in it." for i in range(60))
    html = HTML.replace("The radius is", body + " The radius is")
    ps = [p for p in parse_html(html, PAPER) if p.anchor == "S1.p1"]
    assert len(ps) > 1 and len({p.id for p in ps}) == len(ps)
    assert " ".join(p.text for p in ps).count("Sentence number") == 60
