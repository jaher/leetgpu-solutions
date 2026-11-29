#!/usr/bin/env python3
"""Convert a leetgpu challenge.html file to PROBLEM.md content.

Minimal HTML→Markdown converter tuned to the challenge pages: <p>, <ul>/<li>,
<ol>, <pre>/<code>, <h1-4>, <strong>/<em>, tables, and inline LaTeX kept as
$...$ / $$...$$. <svg> blocks are dropped (diagrams), with a placeholder note.
"""
import re
import sys
from html.parser import HTMLParser


class Converter(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.list_stack = []  # 'ul' | 'ol' with counters
        self.in_pre = False
        self.skip_depth = 0  # inside <svg>/<style>/<script>
        self.inline_tag = None

    def handle_starttag(self, tag, attrs):
        if tag in ('svg', 'style', 'script'):
            if self.skip_depth == 0:
                self.out.append('\n\n*(diagram omitted)*\n')
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in ('h1', 'h2', 'h3', 'h4'):
            level = int(tag[1])
            self.out.append('\n' + '#' * level + ' ')
        elif tag == 'p':
            self.out.append('\n\n')
        elif tag == 'ul':
            self.list_stack.append(('ul', 0))
        elif tag == 'ol':
            self.list_stack.append(('ol', 0))
        elif tag == 'li':
            if self.list_stack:
                kind, _ = self.list_stack[-1]
                if kind == 'ul':
                    self.out.append('\n- ')
                else:
                    kind, n = self.list_stack[-1]
                    self.list_stack[-1] = (kind, n + 1)
                    self.out.append(f'\n{n + 1}. ')
        elif tag == 'pre':
            self.in_pre = True
            self.out.append('\n```\n')
        elif tag == 'code' and not self.in_pre:
            self.out.append('`')
        elif tag == 'strong' or tag == 'b':
            self.out.append('**')
        elif tag == 'em' or tag == 'i':
            self.out.append('*')
        elif tag == 'br':
            self.out.append('\n')
        elif tag == 'tr':
            self.out.append('\n| ')
        elif tag in ('td', 'th'):
            self.out.append(' | ')

    def handle_endtag(self, tag):
        if tag in ('svg', 'style', 'script'):
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in ('h1', 'h2', 'h3', 'h4'):
            self.out.append('\n')
        elif tag == 'p':
            self.out.append('\n')
        elif tag in ('ul', 'ol'):
            if self.list_stack:
                self.list_stack.pop()
                self.out.append('\n')
        elif tag == 'pre':
            self.in_pre = False
            self.out.append('\n```\n')
        elif tag == 'code' and not self.in_pre:
            self.out.append('`')
        elif tag in ('strong', 'b'):
            self.out.append('**')
        elif tag in ('em', 'i'):
            self.out.append('*')

    def handle_data(self, data):
        if self.skip_depth:
            return
        self.out.append(data)

    def text(self):
        t = ''.join(self.out)
        # normalize: collapse >2 blank lines, trim trailing space per line
        t = re.sub(r'[ \t]+\n', '\n', t)
        t = re.sub(r'\n{3,}', '\n\n', t)
        return t.strip() + '\n'


def convert(path):
    with open(path, 'r', encoding='utf-8') as f:
        html = f.read()
    c = Converter()
    c.feed(html)
    text = c.text()
    # LaTeX cleanup: \( ... \) → $...$
    text = text.replace('\\(', '$').replace('\\)', '$')
    text = text.replace('\\[', '$$').replace('\\]', '$$')
    return text


if __name__ == '__main__':
    print(convert(sys.argv[1]))
