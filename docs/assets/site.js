(() => {
  // Highlight plain-text examples without interpreting any example as HTML.
  // Add language-ruby/language-c/language-shell on a code element to override
  // detection; the C preprocessor and installation shell are recognized now.
  const words = {
    ruby: new Set('alias and begin break case class def defined? do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield'.split(' ')),
    c: new Set('auto break case char const continue default do double else enum extern float for if inline int long register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while'.split(' ')),
    shell: new Set('cd echo export gem git make mkdir ruby bundle rake cat'.split(' '))
  };
  function languageFor(code) {
    const annotation = /(?:^|\s)(?:(?:language|lang)-)?(ruby|shell|bash|sh|c)(?=\s|$)/;
    const explicit = code.dataset.language || code.className.match(annotation)?.[1] || code.parentElement.className.match(annotation)?.[1];
    if (explicit) return /^(?:bash|sh)$/.test(explicit) ? 'shell' : explicit;
    const source = code.textContent.trimStart();
    if (source.startsWith('#include ') || code.closest('main')?.querySelector('h1')?.textContent.includes('C API')) return 'c';
    if (/^(?:git clone|cd |ruby extconf\.rb|make(?:\s|$)|gem install|bundle install)/.test(source)) return 'shell';
    return 'ruby';
  }
  const patterns = {
    ruby: [
      ['comment', /^#[^\n]*/], ['str', /^(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')/],
      ['str', /^:[A-Za-z_]\w*[!?]?/], ['num', /^\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?/],
      ['word', /^[A-Za-z_]\w*[!?]?/]
    ],
    c: [
      ['comment', /^\/\/[^\n]*/], ['comment', /^\/\*[\s\S]*?\*\//],
      ['str', /^(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')/],
      ['num', /^\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?/], ['word', /^[A-Za-z_]\w*/]
    ],
    shell: [
      ['comment', /^#[^\n]*/], ['str', /^(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')/],
      ['str', /^https?:\/\/[^\s]+/], ['num', /^\d+(?:\.\d+)?/], ['word', /^[A-Za-z_][\w-]*/]
    ]
  };
  function highlight(code) {
    if (code.classList.contains('highlighted')) return;
    const source = code.textContent;
    const language = languageFor(code);
    if (!patterns[language] || !source) return;
    const fragment = document.createDocumentFragment();
    let plain = '';
    const flush = () => { if (plain) fragment.appendChild(document.createTextNode(plain)); plain = ''; };
    let offset = 0;
    while (offset < source.length) {
      const rest = source.slice(offset);
      let kind, match;
      if (language === 'c' && (offset === 0 || source[offset - 1] === '\n')) {
        match = rest.match(/^[ \t]*#[ \t]*(?:include|define|ifdef|ifndef|endif|else|elif|pragma)\b[^\n]*/)?.[0];
        if (match) kind = 'kw';
      }
      if (!match) for (const [category, pattern] of patterns[language]) {
        match = rest.match(pattern)?.[0];
        if (match) { kind = category; break; }
      }
      if (!match) { plain += source[offset++]; continue; }
      if (kind === 'word') {
        if (words[language].has(match)) kind = 'kw';
        else if (language === 'ruby' && /^[A-Z]/.test(match)) kind = 'type';
        else if (language === 'c' && (/^[A-Z]/.test(match) || /_t$/.test(match))) kind = 'type';
        else if (language === 'ruby' && /^(?:require|puts|raise|map|each|reduce|select|count|gather|where|matmul)$/.test(match)) kind = 'call';
        else kind = null;
      }
      if (kind) {
        flush();
        const span = document.createElement('span');
        span.className = `tok-${kind}`;
        span.textContent = match;
        fragment.appendChild(span);
      } else plain += match;
      offset += match.length;
    }
    flush();
    code.replaceChildren(fragment);
    code.classList.add('highlighted');
    code.dataset.language = language;
  }
  for (const code of document.querySelectorAll('pre > code')) highlight(code);
  if (navigator.clipboard?.writeText) {
    for (const code of document.querySelectorAll('pre > code')) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'copy-code';
      button.textContent = 'Copy';
      button.setAttribute('aria-label', 'Copy code example');
      button.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(code.textContent);
          button.textContent = 'Copied';
        } catch {
          button.textContent = 'Unavailable';
        }
        setTimeout(() => { button.textContent = 'Copy'; }, 1800);
      });
      code.parentElement.before(button);
    }
  }
  const input = document.querySelector('#api-search');
  if (!input) return;
  const groups = Array.from(document.querySelectorAll('.api-group'));
  const items = Array.from(document.querySelectorAll('.api-item'));
  const status = document.querySelector('#api-results');
  const navLinks = Array.from(document.querySelectorAll('.api-sidebar a'));
  const normalize = text => text.toLocaleLowerCase().replace(/\s+/g, ' ').trim();
  const filter = () => {
    const query = normalize(input.value);
    let shown = 0;
    for (const group of groups) {
      const groupMatch = query && normalize(group.querySelector('h2')?.textContent || '').includes(query);
      for (const item of group.querySelectorAll('.api-item')) {
        const visible = !query || groupMatch || normalize(item.textContent).includes(query);
        item.hidden = !visible;
        if (visible) shown++;
      }
      group.hidden = !!query && !groupMatch && !Array.from(group.querySelectorAll('.api-item')).some(item => !item.hidden) && !normalize(group.textContent).includes(query);
    }
    status.textContent = query ? (shown ? `${shown} matching entr${shown === 1 ? 'y' : 'ies'}` : 'No matching entries. Try a broader term.') : '';
  };
  input.addEventListener('input', filter);
  for (const link of navLinks) link.addEventListener('click', () => {
    if (input.value) { input.value = ''; filter(); }
  });
  document.addEventListener('keydown', event => {
    if (event.key === '/' && document.activeElement !== input && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
      event.preventDefault(); input.focus();
    }
    if (event.key === 'Escape' && document.activeElement === input) { input.value = ''; filter(); input.blur(); }
  });
})();
