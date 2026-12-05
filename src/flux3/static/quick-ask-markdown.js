// Render a small Markdown subset using DOM nodes only; model output is never HTML.
window.quickAskMarkdown = (target, source) => {
  function inline(parent, text) {
    const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|~~[^~\n]+~~)/g;
    let start = 0;
    for (const match of text.matchAll(pattern)) {
      parent.append(document.createTextNode(text.slice(start, match.index)));
      const token = match[0];
      const width = token.startsWith('**') || token.startsWith('__') || token.startsWith('~~') ? 2 : 1;
      const tag = token.startsWith('`') ? 'code' : token.startsWith('~~') ? 'del' : width === 2 ? 'strong' : 'em';
      const node = document.createElement(tag);
      node.textContent = token.slice(width, -width);
      parent.append(node);
      start = match.index + token.length;
    }
    parent.append(document.createTextNode(text.slice(start)));
  }
  const fragment = document.createDocumentFragment();
  let paragraph = null, list = null, code = null;
  for (const line of source.split('\n')) {
    if (/^\s*```/.test(line)) {
      paragraph = list = null;
      if (code) { code = null; continue; }
      const pre = document.createElement('pre');
      code = document.createElement('code'); pre.append(code); fragment.append(pre);
      continue;
    }
    if (code) { code.append(document.createTextNode(line + '\n')); continue; }
    if (!line.trim()) { paragraph = list = null; continue; }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    const bullet = line.match(/^\s*(?:([-+*])|\d+[.)])\s+(.+)$/);
    if (heading) {
      const node = document.createElement('h' + Math.min(6, heading[1].length + 2));
      inline(node, heading[2]); fragment.append(node); paragraph = list = null;
    } else if (/^\s*(?:---+|\*\*\*+)\s*$/.test(line)) {
      fragment.append(document.createElement('hr')); paragraph = list = null;
    } else if (bullet) {
      const tag = bullet[1] ? 'UL' : 'OL';
      if (!list || list.tagName !== tag) { list = document.createElement(tag); fragment.append(list); }
      const item = document.createElement('li'); inline(item, bullet[2]); list.append(item); paragraph = null;
    } else if (/^>\s?/.test(line)) {
      const node = document.createElement('blockquote'); inline(node, line.replace(/^>\s?/, ''));
      fragment.append(node); paragraph = list = null;
    } else {
      list = null;
      if (!paragraph) { paragraph = document.createElement('p'); fragment.append(paragraph); }
      else paragraph.append(document.createElement('br'));
      inline(paragraph, line);
    }
  }
  target.replaceChildren(fragment);
};
