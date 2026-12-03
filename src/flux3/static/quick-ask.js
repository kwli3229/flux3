(() => {
  const el = id => document.getElementById(`quick-ask-${id}`);
  const dialog = el('dialog');
  let model = null, busy = false, ready = false;
  const history = [];
  let photos = [], reading = false;
  function renderPhotos() {
    el('photos').replaceChildren();
    photos.forEach((photo, index) => {
      const wrapper = document.createElement('span');
      const image = document.createElement('img');
      image.src = photo.url; image.alt = photo.name;
      const remove = document.createElement('button');
      remove.type = 'button'; remove.textContent = '×';
      remove.setAttribute('aria-label', `Remove ${photo.name}`);
      remove.disabled = busy || reading;
      remove.onclick = () => { photos.splice(index, 1); renderPhotos(); };
      wrapper.append(image, remove); el('photos').append(wrapper);
    });
  }
  async function addPhotos(files) {
    if (busy || reading) return;
    reading = true; controls();
    try {
      for (const file of files) {
        if (photos.length >= 4) throw new Error('Attach up to four photos per question.');
        if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) throw new Error('Use PNG, JPEG or WebP photos.');
        if (file.size > 2 * 1024 * 1024) throw new Error('Each photo must be 2 MiB or smaller.');
        const url = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(new Error('Could not read photo.'));
          reader.readAsDataURL(file);
        });
        const image = new Image(); image.src = url;
        await image.decode();
        photos.push({name: file.name, url});
      }
      el('status').textContent = `${photos.length} photo(s) attached.`;
    } catch (error) { el('status').textContent = error.message; }
    finally { reading = false; controls(); }
  }
  el('drop').onclick = () => { if (!busy && !reading) el('files').click(); };
  el('drop').onkeydown = event => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); el('drop').click(); }
  };
  el('files').onclick = event => event.stopPropagation();
  el('files').onchange = () => { addPhotos([...el('files').files]); el('files').value = ''; };
  dialog.addEventListener('dragover', event => { event.preventDefault(); event.stopPropagation(); });
  dialog.addEventListener('drop', event => {
    event.preventDefault(); event.stopPropagation();
    addPhotos([...event.dataTransfer.files]);
  });
  async function api(path, body) {
    const response = await fetch(path, body === undefined ? {} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || data.detail || response.statusText);
    return data;
  }
  function controls() {
    el('send').disabled = busy || reading || !ready;
    el('clear').disabled = busy || reading;
    el('files').disabled = busy || reading;
    renderPhotos();
    el('retry').disabled = busy;
  }
  function message(role, text) {
    const item = document.createElement('p');
    const label = document.createElement('strong');
    label.textContent = role === 'user' ? 'You: ' : 'Maya: ';
    item.append(label, document.createTextNode(text));
    el('history').append(item);
    item.scrollIntoView({block: 'nearest'});
  }
  async function load() {
    if (busy) return;
    busy = true; ready = false;
    el('retry').hidden = true;
    el('status').textContent = 'Loading Maya…';
    controls();
    try {
      if (!model) {
        const models = (await api('/v1/models')).data.filter(m => m.family === 'text-maya');
        model = models.find(m => m.id === 'inkling-2-mini-abliterated-ud-q4-xl-maya')?.id;
        if (!model) throw new Error('The abliterated Maya stack is unavailable.');
      }
      await api('/v1/stacks/load', {id: model});
      ready = true;
      el('status').textContent = `Ready · ${model}`;
    } catch (error) {
      el('status').textContent = error.message;
      el('retry').hidden = false;
    } finally { busy = false; controls(); }
  }
  el('btn').onclick = () => {
    if (!dialog.open) dialog.showModal();
    el('input').focus();
    load();
  };
  el('close').onclick = () => dialog.close();
  el('retry').onclick = load;
  el('clear').onclick = () => { history.length = 0; photos = []; renderPhotos(); el('history').replaceChildren(); };
  el('input').onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!busy && ready) el('form').requestSubmit();
    }
  };
  el('form').onsubmit = async event => {
    event.preventDefault();
    const text = el('input').value.trim();
    if (!text || busy || reading || !ready) return;
    const attached = [...photos];
    const content = attached.length ? [
      {type: 'text', text},
      ...attached.map(photo => ({type: 'image_url', image_url: {url: photo.url}})),
    ] : text;
    busy = true; controls();
    el('status').textContent = 'Thinking…';
    try {
      // The render queue may have switched stacks since the popup opened.
      await api('/v1/stacks/load', {id: model});
      const data = await api('/v1/chat/completions', {
        model, stream: false, max_tokens: 2048, temperature: 0.5, reasoning_effort: 'none',
        messages: [{role: 'system', content: 'Answer the user clearly and concisely.'},
          ...history, {role: 'user', content}],
      });
      const answer = data.choices?.[0]?.message?.content;
      if (typeof answer !== 'string' || !answer.trim()) throw new Error('Maya returned an empty answer.');
      // Keep photo payloads out of subsequent turns to bound request size.
      const remembered = text + (attached.length ? `\n[${attached.length} photos were attached to this question; reattach to inspect again.]` : '');
      history.push({role: 'user', content: remembered}, {role: 'assistant', content: answer});
      message('user', text);
      for (const photo of attached) {
        const image = document.createElement('img'); image.src = photo.url; image.alt = photo.name;
        image.className = 'quick-ask-sent-photo'; el('history').append(image);
      }
      message('assistant', answer);
      photos = [];
      if (el('input').value.trim() === text) el('input').value = '';
      el('status').textContent = `Ready · ${model}`;
    } catch (error) {
      ready = false;
      el('status').textContent = error.message;
      el('retry').hidden = false;
    } finally { busy = false; controls(); }
  };
})();
