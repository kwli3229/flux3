(() => {
  const el = id => document.getElementById(`quick-ask-${id}`);
  const dialog = el('dialog');
  const status = el('status');

  function setStatus(text, state = '') {
    if (status.textContent !== text) status.textContent = text;
    status.dataset.state = state;
  }
  const model = 'qwen4-35b-a3b-uncensored-nvfp4-basalt';
  let ready = false, modelCheck = null;
  let pendingMessages = 0;
  let nextRequested = false;
  let askBatch;
  let wakeModelWait;
  const runNext = Symbol('run Ask between renders');
  const maxPendingMessages = 8;
  const history = [];
  const historyKey = 'flux3.ask.history.v1';
  const contextExchanges = 8;
  const contextCharacters = 24_000;
  let photos = [], reading = false;

  function recentContext() {
    let start = history.length;
    let remaining = contextCharacters;
    while (start >= 2 && history.length - start < contextExchanges * 2) {
      const size = history[start - 2].content.length + history[start - 1].content.length;
      if (size > remaining) break;
      start -= 2;
      remaining -= size;
    }
    return history.slice(start);
  }

  function saveConversation() {
    try {
      if (history.length) sessionStorage.setItem(historyKey, JSON.stringify(history.slice(-100)));
      else sessionStorage.removeItem(historyKey);
    } catch { /* The open page still keeps the conversation in memory. */ }
  }

  function finalAnswer(content, streaming = false) {
    // Qwen can emit a closing tag without an opening tag. Wait until the
    // boundary is known before displaying any text from a streaming reply.
    const closingTags = Array.from(content.matchAll(/<\/think\s*>/gi));
    const closing = closingTags.at(-1);
    if (streaming && !closing) return '';
    const answer = closing ? content.slice(closing.index + closing[0].length) : content;
    const opening = answer.search(/<think(?:\s[^>]*)?>/i);
    const visible = opening < 0 ? answer : answer.slice(0, opening);
    const tagStart = visible.lastIndexOf('<');
    if (tagStart >= 0) {
      const tail = visible.slice(tagStart).trimEnd().toLowerCase();
      if ('<think>'.startsWith(tail)) return visible.slice(0, tagStart).trim();
    }
    return visible.trim();
  }

  function restoreConversation() {
    try {
      const saved = JSON.parse(sessionStorage.getItem(historyKey));
      if (!Array.isArray(saved) || saved.length % 2 !== 0) return;
      if (!saved.every((turn, index) => turn?.role === (index % 2 ? 'assistant' : 'user') &&
        typeof turn.content === 'string')) return;
      for (let i = Math.max(0, saved.length - 100); i < saved.length; i += 2) {
        const content = finalAnswer(saved[i + 1].content);
        if (content) history.push(saved[i], {role: 'assistant', content});
      }
      saveConversation();
    } catch { /* An unavailable or invalid session starts with an empty conversation. */ }
  }
  function renderPhotos() {
    el('photos').replaceChildren();
    photos.forEach((photo, index) => {
      const wrapper = document.createElement('span');
      const image = document.createElement('img');
      image.src = photo.url; image.alt = photo.name;
      const remove = document.createElement('button');
      remove.type = 'button'; remove.textContent = '×';
      remove.setAttribute('aria-label', `Remove ${photo.name}`);
      remove.disabled = reading;
      remove.onclick = () => { photos.splice(index, 1); renderPhotos(); };
      wrapper.append(image, remove); el('photos').append(wrapper);
    });
  }
  async function addPhotos(files) {
    if (reading) return;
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
      setStatus(`${photos.length} photo(s) attached.`);
    } catch (error) { setStatus(error.message); }
    finally { reading = false; controls(); }
  }
  el('drop').onclick = () => { if (!reading) el('files').click(); };
  el('drop').onkeydown = event => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); el('drop').click(); }
  };
  el('files').onclick = event => event.stopPropagation();
  el('files').onchange = () => { addPhotos([...el('files').files]); el('files').value = ''; };
  el('chat').addEventListener('dragover', event => { event.preventDefault(); event.stopPropagation(); });
  el('chat').addEventListener('drop', event => {
    event.preventDefault(); event.stopPropagation();
    addPhotos([...event.dataTransfer.files]);
  });
  async function api(path, body) {
    const response = await fetch(path, body === undefined ? {cache: 'no-store'} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error?.message || data.detail || response.statusText);
      error.status = response.status;
      throw error;
    }
    return data;
  }
  function ensureQwenLoaded() {
    if (modelCheck) return modelCheck;
    modelCheck = (async () => {
      if (!ready) setStatus('Checking…');
      try {
        await waitForQwen();
        ready = true;
        el('retry').hidden = true;
        setStatus('Ready');
        return model;
      } catch (error) {
        if (error === runNext) throw error;
        ready = false;
        el('retry').hidden = false;
        setStatus(error.message);
        throw error;
      } finally {
        modelCheck = null;
        controls();
      }
    })();
    return modelCheck;
  }
  async function waitForQwen() {
    while (true) {
      const health = await api('/health').catch(error => {
        if (error.status !== 503) throw error;
        return {status: 'loading'};
      });
      if (health.status === 'ok' && health.model === model) return;
      if (!dialog.open && !pendingMessages) throw new Error('Open Ask to load Qwen4.');
      ready = false;
      controls();
      setStatus('Loading…', 'loading');
      try {
        await api('/v1/stacks/load', {id: model});
        return;
      } catch (error) {
        // Flux3 reserves the engine atomically and returns 409 until renders drain.
        if (error.status !== 409) throw error;
        setStatus('Waiting for GPU queue…', 'waiting');
        if (pendingMessages && nextRequested) throw runNext;
        await new Promise(resolve => {
          const timer = setTimeout(resolve, 2500);
          wakeModelWait = () => { clearTimeout(timer); resolve(); };
        });
        wakeModelWait = undefined;
        if (pendingMessages && nextRequested) throw runNext;
        if (!dialog.open && !pendingMessages) throw new Error('Open Ask to load Qwen4.');
      }
    }
  }

  const askTasks = [];
  const upsamplerTasks = [];
  let runningTask = false;

  function runTask(run, priority = false) {
    return new Promise((resolve, reject) => {
      const queue = priority ? askTasks : upsamplerTasks;
      queue.push({run, resolve, reject});
      drainTasks();
    });
  }

  async function drainTasks() {
    if (runningTask) return;
    runningTask = true;
    try {
      while (askTasks.length || upsamplerTasks.length) {
        const ask = askTasks.shift();
        const task = ask || upsamplerTasks.shift();
        try {
          task.resolve(await task.run());
        } catch (error) {
          if (!ask && error === runNext) upsamplerTasks.unshift(task);
          else task.reject(error);
        }
        if (!askTasks.length && askBatch) {
          const {reader} = askBatch;
          askBatch = undefined;
          nextRequested = false;
          await reader.cancel().catch(() => {});
          controls();
        }
      }
    } finally {
      runningTask = false;
    }
  }

  window.studioAsk = {ensureModel: ensureQwenLoaded, runTask};
  function controls() {
    const full = pendingMessages >= maxPendingMessages;
    el('send').disabled = reading || full;
    el('next').disabled = nextRequested || (!pendingMessages && reading);
    el('send').title = full ? 'Ask queue is full' : 'Send (Enter)';
    el('clear').disabled = pendingMessages > 0 || reading;
    el('files').disabled = reading;
    renderPhotos();
    el('retry').disabled = Boolean(modelCheck);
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
  async function openAskBatch() {
    const response = await fetch('/v1/studio/ask/next', {method: 'POST'});
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new Error(data?.error?.message || 'Could not cut in line.');
    }
    // Keep this stream open across replies. Closing it releases the render queue.
    const reader = response.body.getReader();
    try {
      const decoder = new TextDecoder();
      let token = '';
      while (!token.includes('\n')) {
        const {done, value} = await reader.read();
        if (done) throw new Error('Ask reservation closed before it was ready.');
        token += decoder.decode(value, {stream: true});
      }
      return {token: token.split('\n', 1)[0], reader};
    } catch (error) {
      await reader.cancel().catch(() => {});
      throw error;
    }
  }
  async function streamAnswer(payload, update, batchToken) {
    const headers = {'Content-Type': 'application/json'};
    if (batchToken) headers['X-Flux3-Ask-Batch'] = batchToken;
    const response = await fetch('/v1/chat/completions', {
      method: 'POST', headers,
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
          if (typeof text === 'string') {
            answer += text;
            const visible = finalAnswer(answer, true);
            if (visible) update(visible);
          }
        }
        if (done) break;
      }
    } finally { reader.releaseLock(); }
    const visible = finalAnswer(answer);
    if (visible) update(visible);
    return visible;
  }
  async function load() {
    if (modelCheck || runningTask) return;
    el('retry').hidden = true;
    const loading = ensureQwenLoaded();
    controls();
    try { await loading; }
    catch { /* The shared model status displays the error. */ }
  }
  el('btn').onclick = () => {
    if (!dialog.open) dialog.showModal();
    el('input').focus();
    load();
  };
  el('close').onclick = () => dialog.close();
  el('retry').onclick = load;
  setInterval(() => {
    if (dialog.open && !runningTask && !modelCheck && el('retry').hidden) {
      ensureQwenLoaded().catch(() => { /* The shared status displays the error. */ });
    }
  }, 2500);
  function showGreeting() {
    const greeting = message('assistant', 'What would you like to generate?');
    greeting.querySelector('.quick-ask-role').remove();
  }
  el('clear').onclick = () => {
    history.length = 0;
    photos = [];
    renderPhotos();
    el('history').replaceChildren();
    saveConversation();
    showGreeting();
  };
  controls();
  restoreConversation();
  if (history.length) {
    for (const turn of history) message(turn.role, turn.content);
  } else {
    showGreeting();
  }
  el('input').onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!el('send').disabled) el('form').requestSubmit(el('send'));
    }
  };
  el('next').onclick = event => {
    if (!pendingMessages) return;
    event.preventDefault();
    nextRequested = true;
    wakeModelWait?.();
    controls();
  };
  el('form').onsubmit = async event => {
    event.preventDefault();
    const text = el('input').value.trim();
    if (!text || reading || pendingMessages >= maxPendingMessages) return;
    if (event.submitter === el('next')) {
      nextRequested = true;
      wakeModelWait?.();
    }
    const attached = [...photos];
    const content = attached.length ? [
      {type: 'text', text},
      ...attached.map(photo => ({type: 'image_url', image_url: {url: photo.url}})),
    ] : text;
    el('input').value = '';
    photos = [];
    pendingMessages++;
    controls();
    if (!runningTask && !modelCheck) setStatus('Queued…', 'waiting');
    message('user', text);
    for (const photo of attached) {
      const image = document.createElement('img'); image.src = photo.url; image.alt = photo.name;
      image.className = 'quick-ask-sent-photo'; el('history').append(image);
    }
    const answerItem = message('assistant', nextRequested ? 'Cutting in line…' : 'Queued…');
    const answerText = answerItem.lastChild;
    answerText.dataset.state = 'waiting';
    try {
      await runTask(async () => {
        if (!nextRequested) {
          try { await ensureQwenLoaded(); }
          catch (error) { if (error !== runNext) throw error; }
        }
        const next = nextRequested;
        if (next) {
          if (!askBatch) {
            setStatus('Cutting in line…', 'waiting');
            answerText.textContent = 'Cutting in line…';
            askBatch = await openAskBatch();
          }
        }
        setStatus('Thinking…');
        answerText.textContent = 'Thinking…';
        delete answerText.dataset.state;
        const answer = await streamAnswer({
          model, max_tokens: 2048, temperature: 0.5, reasoning_effort: 'none',
          messages: [{role: 'system', content: `You are Quick Ask, a concise creative assistant for image and video generation in Studio. Help users brainstorm, write, and refine ready-to-use prompts for diffusion transformers (DiT) and Stable Diffusion (SD/SDXL), while also answering ordinary questions naturally.
For image prompts, describe the subject, action or pose, composition, environment, lighting, camera perspective, materials, and visual style as relevant. Prefer concrete visual details over generic quality buzzwords. Preserve the user's intent and requested constraints.
For video prompts, describe the initial scene, subject motion, camera movement, timing, and final state. Keep actions physically coherent and feasible for a short clip. For continuations, focus on what happens next while preserving identity, setting, and continuity; avoid restarting the scene unless requested.
Adapt to the named model: use clear natural-language descriptions for DiT models, and concise descriptive phrases or tags for SD when appropriate. Architecture alone does not determine prompt syntax; do not invent model-specific weights, negative-prompt support, or settings. Provide a separate negative prompt only when requested or known to be supported. Distinguish prompt text from optional generation settings.
When images are attached, ground suggestions in visible details and distinguish observations from proposed changes. Do not claim to see images from earlier turns that are no longer attached.
If the request is clear, provide a usable prompt directly without unnecessary questions. Ask one short clarifying question only when a missing detail materially changes the result. Put the final prompt in a clean copyable block, with minimal explanation. Offer alternatives only when useful or requested. Do not claim to generate media or dispatch jobs; you help prepare the prompts.`},
            ...recentContext(), {role: 'user', content}],
        }, text => {
          delete answerText.dataset.state;
          const pane = el('history');
          const atBottom = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 60;
          window.quickAskMarkdown(answerText, text);
          if (atBottom) pane.scrollTop = pane.scrollHeight;
        }, askBatch?.token);
        if (typeof answer !== 'string' || !answer.trim()) throw new Error('Qwen4 returned an empty answer.');
        // Save this exchange before the scheduler starts the next Ask turn.
        const remembered = text + (attached.length ? `\n[${attached.length} photos were attached to this question; reattach to inspect again.]` : '');
        history.push({role: 'user', content: remembered}, {role: 'assistant', content: answer});
        saveConversation();
        setStatus('Ready');
      }, true);
    } catch (error) {
      delete answerText.dataset.state;
      answerText.textContent = error.message || String(error);
      setStatus(answerText.textContent);
    } finally {
      pendingMessages--;
      if (!pendingMessages) nextRequested = false;
      controls();
    }
  };
})();
