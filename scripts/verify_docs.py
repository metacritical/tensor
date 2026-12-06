"""Check relative documentation routes and execute the Ruby tutorial blocks."""
import argparse
from html.parser import HTMLParser
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links, self.ids, self.blocks = [], set(), []
        self.block = None
        self.feed(path.read_text(encoding='utf-8'))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        name = attrs.get('id')
        if name:
            assert name not in self.ids, f'duplicate id: {name}'
            self.ids.add(name)
        self.links.extend(attrs[key] for key in ('href', 'src') if key in attrs)
        if tag == 'pre':
            self.block = []

    def handle_endtag(self, tag):
        if tag == 'pre' and self.block is not None:
            self.blocks.append(''.join(self.block))
            self.block = None

    def handle_data(self, data):
        if self.block is not None:
            self.block.append(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ruby', help='Ruby executable for running tutorial code')
    parser.add_argument('--installed', action='store_true', help='Use the installed gem instead of the checkout')
    args = parser.parse_args()
    pages = {path: Page(path) for path in DOCS.glob('*.html')}
    for source, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = source.parent / url.path if url.path else source
            assert target.is_file(), f'{source.name}: missing {link}'
            if url.fragment:
                assert url.fragment in pages[target].ids, f'{source.name}: missing {link}'
    print(f'Verified local links and assets in {len(pages)} pages.')
    if args.ruby:
        blocks = pages[DOCS / 'tutorials.html'].blocks
        command = [args.ruby] + ([] if args.installed else ['-I.', '-Ilib'])
        subprocess.run(command + ['-rtensor', '-e', '\n\n'.join(blocks)], cwd=ROOT, check=True)
        print(f'Ran all {len(blocks)} Ruby tutorial blocks.')


if __name__ == '__main__':
    main()
