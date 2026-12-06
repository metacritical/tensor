"""Refresh checked-in static Markdown pages. Requires pandoc only when editing docs."""
from pathlib import Path
from subprocess import check_output

DOCS = Path(__file__).resolve().parent.parent / 'docs'
NAV = '''<a class="skip" href="#main">Skip to content</a><header class="wrap nav"><a class="brand" href="index.html"><span class="brand-mark" aria-hidden="true">T</span> TensorRB</a><nav class="nav-links" aria-label="Primary navigation"><a href="index.html">Overview</a><a href="tutorials.html">Learn</a><a href="api.html">Ruby API</a><a href="numpy.html">NumPy migration</a><a href="c-api.html">C API</a></nav></header>'''
FOOTER = '''<footer class="wrap footer"><span>TensorRB · Developer notes</span><div class="footer-links"><a href="numpy.html">NumPy migration</a><a href="api.html">Ruby API</a></div></footer>'''

for name, title in [
    ('compatibility', 'Ruby compatibility ledger'),
    ('numpy-audit', 'NumPy API audit'),
    ('tensors-and-collections', 'Tensors and Ruby Collections'),
    ('integrations', 'Integrations and File Formats'),
]:
    markdown = DOCS / f'{name}.md'
    body = check_output(['pandoc', '--from=gfm', '--to=html5', '--syntax-highlighting=none', str(markdown)], text=True)
    result = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
              '<meta name="viewport" content="width=device-width, initial-scale=1">'
              f'<title>{title} — TensorRB</title><link rel="icon" href="assets/favicon.svg">'
              f'<link rel="stylesheet" href="assets/site.css"><script src="assets/site.js" defer></script></head><body>{NAV}'
              f'<main class="wrap longform" id="main">{body}</main>{FOOTER}</body></html>\n')
    (DOCS / f'{name}.html').write_text(result, encoding='utf-8')
