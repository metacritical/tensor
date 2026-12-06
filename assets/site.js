(() => {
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
