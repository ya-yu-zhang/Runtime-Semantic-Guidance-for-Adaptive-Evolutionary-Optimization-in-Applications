"""Assemble the anonymized ESWA upload package from the built v3 manuscript and supplement.

    python paper/eswa_v2/make_submission.py [--out DIR]

Run build_v3.py and build_sm_v3.py first. Produces, in DIR:
  manuscript/            anonymized LaTeX source (manuscript.tex, references.bib, .bbl, class files,
                         Figure_N.pdf) compiled once to verify it; zipped as manuscript_source.zip
  Figure_N.pdf           each figure as a separate vector file, numbered in order of appearance
  manuscript.pdf         anonymized manuscript (for checking; the system builds its own PDF)
  supplementary/         anonymized supplementary source; Supplementary_material.pdf
  highlights.txt/.docx   3-5 highlights, each <= 85 characters including spaces
The title page and the cover letter contain author details and are kept outside this script
(they are not part of the public repository).
"""
import argparse
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

HIGHLIGHTS = [
    "The value of runtime LLM advice is measured with cloned optimizer states",
    "LLM advice is harmful on black-box functions and useful on semantic UAV instances",
    "A gate learned from counterfactual data decides when to ask and how much to trust",
    "On a fresh test set the gate avoids harmful advice and keeps useful advice",
    "Ablations cover gate decisions, semantic context, adversarial advice and a second LLM",
]
CLASS_FILES = ["cas-sc.cls", "cas-common.sty", "cas-model2-names.bst"]
BIBS = [ROOT / "paper" / "eswa" / "references.bib", HERE / "references_v2_additions.bib",
        HERE / "references_v3_additions.bib"]
BIB_LINE = r"\bibliography{../eswa/references,references_v2_additions,references_v3_additions}"


def merged_bib():
    """Concatenate the bib files, keeping the first entry of each key."""
    out, seen = [], set()
    for b in BIBS:
        text = b.read_text(encoding="utf-8")
        for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,.*?\n\}\s*$", text, flags=re.S | re.M):
            if m.group(1).lower() in seen:
                continue
            seen.add(m.group(1).lower())
            out.append(m.group(0).strip())
    return "\n\n".join(out) + "\n", seen


def latex(dirpath, name, bib=True):
    def run(*cmd):
        return subprocess.run(cmd, cwd=dirpath, capture_output=True, text=True, errors="replace")
    run("pdflatex", "-interaction=nonstopmode", name + ".tex")
    if bib:
        run("bibtex", name)
    run("pdflatex", "-interaction=nonstopmode", name + ".tex")
    r = run("pdflatex", "-interaction=nonstopmode", name + ".tex")
    bad = [l for l in r.stdout.splitlines() if l.startswith("!") or "undefined" in l]
    assert not bad, bad[:5]
    for ext in (".aux", ".log", ".out", ".blg", ".abs"):
        (dirpath / (name + ext)).unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "LINSHI_paper" / "ESWA_v3_submission"))
    out = Path(ap.parse_args(argv).out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- manuscript source with figures renamed in order of appearance
    tex = (HERE / "SLIM_SACCCA_ESWA_v3.tex").read_text(encoding="utf-8")
    assert BIB_LINE in tex
    tex = tex.replace(BIB_LINE, r"\bibliography{references}")
    figs = re.findall(r"\\includegraphics\[[^\]]*\]\{(figs/[^}]+\.pdf)\}", tex)
    md = out / "manuscript"
    shutil.rmtree(md, ignore_errors=True)
    md.mkdir()
    for k, f in enumerate(figs, 1):
        tex = tex.replace("{" + f + "}", "{Figure_%d.pdf}" % k)
        shutil.copy(HERE / f, md / ("Figure_%d.pdf" % k))
        shutil.copy(HERE / f, out / ("Figure_%d.pdf" % k))
    bib, keys = merged_bib()
    cited = set(k.strip().lower() for c in re.findall(r"\\citep?\{([^}]+)\}", tex) for k in c.split(","))
    assert cited <= keys, cited - keys
    (md / "references.bib").write_text(bib, encoding="utf-8")
    (md / "manuscript.tex").write_text(tex, encoding="utf-8")
    for c in CLASS_FILES:
        shutil.copy(HERE / c, md / c)
    latex(md, "manuscript")
    shutil.copy(md / "manuscript.pdf", out / "manuscript.pdf")
    with zipfile.ZipFile(out / "manuscript_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(md.iterdir()):
            if f.suffix != ".pdf" or f.name.startswith("Figure_"):
                z.write(f, f.name)

    # ---- supplementary material (anonymized, no bibliography)
    sd = out / "supplementary"
    shutil.rmtree(sd, ignore_errors=True)
    sd.mkdir()
    sm = (HERE / "SLIM_SACCCA_ESWA_v3_sm.tex").read_text(encoding="utf-8")
    (sd / "supplementary.tex").write_text(sm, encoding="utf-8")
    for c in CLASS_FILES:
        shutil.copy(HERE / c, sd / c)
    latex(sd, "supplementary", bib="\\bibliography" in sm)
    shutil.copy(sd / "supplementary.pdf", out / "Supplementary_material.pdf")

    # ---- highlights as a separate editable file
    for h in HIGHLIGHTS:
        assert len(h) <= 85, (len(h), h)
    assert 3 <= len(HIGHLIGHTS) <= 5
    (out / "highlights.txt").write_text("\n".join(HIGHLIGHTS) + "\n", encoding="utf-8")
    try:
        import docx
        d = docx.Document()
        d.add_heading("Highlights", level=1)
        for h in HIGHLIGHTS:
            d.add_paragraph(h, style="List Bullet")
        d.save(out / "highlights.docx")
    except ImportError:
        pass

    # ---- anonymity check on everything that reviewers see
    import fitz
    names = ["Shu-Chuan", "Ya-Yu", "Tong-Bang", "Shyi-Ming", "Vaclav", "Snasel", "Jeng-Shyang",
             "nuist", "dlmu", "asia.edu", "vsb.cz", "github", "SLIM-SACCCA", "ORCID"]
    for pdf in ("manuscript.pdf", "Supplementary_material.pdf"):
        doc = fitz.open(out / pdf)
        text = " ".join(p.get_text() for p in doc) + " " + str(doc.metadata)
        hits = [n for n in names if n.lower() in text.lower()]
        assert not hits, (pdf, hits)
        print(pdf, len(doc), "pages, no identifying strings")
    print("figures:", ", ".join("Figure_%d <- %s" % (k, f) for k, f in enumerate(figs, 1)))
    print("written", out)


if __name__ == "__main__":
    main()
