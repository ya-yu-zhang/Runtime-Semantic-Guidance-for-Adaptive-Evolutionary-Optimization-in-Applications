"""Build supplementary and main ESWA PDFs from current, checked-in sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'paper/eswa'


def main():
    subprocess.run([sys.executable, str(ROOT/'tools/sync_paper_results.py'), '--check'], check=True)
    for document in ('SLIM_SACCCA_ESWA_sm', 'SLIM_SACCCA_ESWA'):
        command = ['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
                   '-halt-on-error', document + '.tex']
        subprocess.run(command, cwd=PACKAGE, check=True)
        auxiliary = (PACKAGE / (document + '.aux')).read_text()
        if '\\citation{' in auxiliary:
            subprocess.run(['bibtex', document], cwd=PACKAGE, check=True)
        subprocess.run(command, cwd=PACKAGE, check=True)
        subprocess.run(command, cwd=PACKAGE, check=True)
        subprocess.run(command, cwd=PACKAGE, check=True)
        log = (PACKAGE / (document + '.log')).read_text(errors='replace')
        if 'undefined references' in log or 'undefined citations' in log:
            raise RuntimeError(f'Unresolved references in {document}')
        print('Built', document + '.pdf')


if __name__ == '__main__':
    main()
