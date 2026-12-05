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
  async function ensureQwenLoaded() {
    const health = await api('/health');
    if (health.status !== 'ok' || health.model !== model) {
      el('status').textContent = 'Loading…';
      await api('/v1/stacks/load', {id: model});
    }
  }
  function controls() {
    el('send').disabled = busy || reading || !ready;
    el('clear').disabled = busy || reading;
    el('files').disabled = busy || reading;
    renderPhotos();
    el('retry').disabled = busy;
  }
  function message(role, text) {
    const item = document.createElement('div');
    item.className = 'quick-ask-message';
    const label = document.createElement('strong');
    label.textContent = role === 'user' ? 'You: ' : 'Qwen4: ';
    label.className = 'quick-ask-role';
    const body = document.createElement('div');
    body.className = 'quick-ask-body';
    if (role === 'assistant') window.quickAskMarkdown(body, text);
    else body.textContent = text;
    item.append(label, body);
    el('history').append(item);
    item.scrollIntoView({block: 'nearest'});
    return item;
  }
  async function streamAnswer(payload, update) {
    const response = await fetch('/v1/chat/completions', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...payload, stream: true}),
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error?.message || response.statusText);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '', answer = '';
    try {
      while (true) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value, {stream: !done});
        const lines = buffer.split('\n');
        buffer = lines.pop();
        if (done && buffer) lines.push(buffer);
        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const raw = line.slice(5).trim();
          if (!raw || raw === '[DONE]') continue;
          const data = JSON.parse(raw);
          if (data.error) throw new Error(data.error.message || 'Response failed.');
          const text = data.choices?.[0]?.delta?.content;
          if (typeof text === 'string') { answer += text; update(answer); }
        }
        if (done) break;
      }
    } finally { reader.releaseLock(); }
    return answer;
  }
  async function load() {
    if (busy) return;
    busy = true; ready = false;
    el('retry').hidden = true;
    el('status').textContent = 'Checking…';
    controls();
    try {
      if (!model) {
        const models = (await api('/v1/models')).data;
        model = models.find(m => m.id === 'qwen4-35b-a3b-uncensored-q4-llama')?.id;
        if (!model) throw new Error('The Qwen4 uncensored Q4 stack is unavailable.');
      }
      await ensureQwenLoaded();
      ready = true;
      el('status').textContent = 'Ready';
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
  function resetConversation() {
    history.length = 0; photos = []; renderPhotos(); el('history').replaceChildren();
    const greeting = message('assistant', 'What would you like to generate?');
    greeting.querySelector('.quick-ask-role').remove();
  }
  el('clear').onclick = resetConversation;
  resetConversation();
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
    el('input').value = '';
    photos = [];
    busy = true; controls();
    el('status').textContent = 'Thinking…';
    const userItem = message('user', text);
    const sentPhotos = attached.map(photo => {
      const image = document.createElement('img'); image.src = photo.url; image.alt = photo.name;
      image.className = 'quick-ask-sent-photo'; el('history').append(image);
      return image;
    });
    const answerItem = message('assistant', '…');
    const answerText = answerItem.lastChild;
    try {
      // The render queue may have switched stacks since the popup opened.
      await ensureQwenLoaded();
      const answer = await streamAnswer({
        model, max_tokens: 2048, temperature: 0.5, reasoning_effort: 'none',
        messages: [{role: 'system', content: `You are Quick Ask, a concise creative assistant for image and video generation in Studio. Help users brainstorm, write, and refine ready-to-use prompts for diffusion transformers (DiT) and Stable Diffusion (SD/SDXL), while also answering ordinary questions naturally.
For image prompts, describe the subject, action or pose, composition, environment, lighting, camera perspective, materials, and visual style as relevant. Prefer concrete visual details over generic quality buzzwords. Preserve the user's intent and requested constraints.
For video prompts, describe the initial scene, subject motion, camera movement, timing, and final state. Keep actions physically coherent and feasible for a short clip. For continuations, focus on what happens next while preserving identity, setting, and continuity; avoid restarting the scene unless requested.
Adapt to the named model: use clear natural-language descriptions for DiT models, and concise descriptive phrases or tags for SD when appropriate. Architecture alone does not determine prompt syntax; do not invent model-specific weights, negative-prompt support, or settings. Provide a separate negative prompt only when requested or known to be supported. Distinguish prompt text from optional generation settings.
When images are attached, ground suggestions in visible details and distinguish observations from proposed changes. Do not claim to see images from earlier turns that are no longer attached.
If the request is clear, provide a usable prompt directly without unnecessary questions. Ask one short clarifying question only when a missing detail materially changes the result. Put the final prompt in a clean copyable block, with minimal explanation. Offer alternatives only when useful or requested. Do not claim to generate media or dispatch jobs; you help prepare the prompts.`},
          ...history, {role: 'user', content}],
      }, text => {
        const pane = el('history');
        const atBottom = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 60;
        window.quickAskMarkdown(answerText, text);
        if (atBottom) pane.scrollTop = pane.scrollHeight;
      });
      if (typeof answer !== 'string' || !answer.trim()) throw new Error('Qwen4 returned an empty answer.');
      // Keep photo payloads out of subsequent turns to bound request size.
      const remembered = text + (attached.length ? `\n[${attached.length} photos were attached to this question; reattach to inspect again.]` : '');
      history.push({role: 'user', content: remembered}, {role: 'assistant', content: answer});
      el('status').textContent = 'Ready';
    } catch (error) {
      userItem.remove(); sentPhotos.forEach(image => image.remove()); answerItem.remove();
      if (!el('input').value.trim()) el('input').value = text;
      photos = attached;
      ready = false;
      el('status').textContent = error.message;
      el('retry').hidden = false;
    } finally { busy = false; controls(); }
  };
})();
