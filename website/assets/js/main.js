(() => {
  'use strict';
  const data = window.PUNCTUM_DATA;
  const time = seconds => `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;
  const frameContainer = document.querySelector('#example-frames');
  const panel = document.querySelector('#example-panel');
  const tabs = [...document.querySelectorAll('[data-example]')];

  function showExample(key, focus = false) {
    const example = data.examples.find(row => row.key === key);
    tabs.forEach(tab => {
      const selected = tab.dataset.example === key;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected && focus) tab.focus();
    });
    panel.setAttribute('aria-labelledby', `tab-${key}`);
    frameContainer.replaceChildren(...example.frames.map(frame => {
      const figure = document.createElement('figure');
      const image = document.createElement('img');
      image.src = frame.src;
      image.alt = `${example.modality} example, evidence frame at ${time(frame.seconds)}`;
      image.loading = 'lazy';
      const caption = document.createElement('figcaption');
      caption.textContent = time(frame.seconds);
      figure.append(image, caption);
      return figure;
    }));
    document.querySelector('#example-split').textContent = example.split;
    document.querySelector('#example-type').textContent = example.type;
    document.querySelector('#example-evidence').textContent = `Evidence: [${example.timestamp}]`;
    document.querySelector('#example-question').textContent = example.question;
    document.querySelector('#example-choices').replaceChildren(...example.choices.map(choice => {
      const item = document.createElement('li');
      item.textContent = choice;
      if (choice.startsWith(example.answer + '.')) {
        item.className = 'correct';
        const label = document.createElement('span');
        label.className = 'correct-label';
        label.textContent = 'Correct answer';
        item.append(label);
      }
      return item;
    }));
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => showExample(tab.dataset.example));
    tab.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        showExample(tabs[next].dataset.example, true);
      }
    });
  });
  if (frameContainer && panel && tabs.length) showExample('audio');

  const resultsBody = document.querySelector('#results-body');
  function showResults(family = 'all') {
    const rows = data.results.filter(row => family === 'all' || row.family === family);
    resultsBody.replaceChildren(...rows.map(row => {
      const tr = document.createElement('tr');
      if (row.ours) tr.className = 'ours';
      [row.model, row.size, row.accuracy.toFixed(2), row.miou.toFixed(2), row.joint.toFixed(2)].forEach((value, index) => {
        const cell = document.createElement(index === 0 ? 'th' : 'td');
        if (index === 0) cell.scope = 'row';
        cell.textContent = value;
        if ((index === 2 && row.accuracy === 74.36) || (index === 3 && row.miou === 38.02) || (index === 4 && row.joint === 27.81)) cell.className = 'best';
        tr.append(cell);
      });
      return tr;
    }));
  }
  document.querySelector('#family-filter').addEventListener('change', event => showResults(event.target.value));
  showResults();

  const menuButton = document.querySelector('.menu-toggle');
  const navigation = document.querySelector('#main-nav');
  menuButton.addEventListener('click', () => {
    const expanded = menuButton.getAttribute('aria-expanded') === 'true';
    menuButton.setAttribute('aria-expanded', String(!expanded));
    navigation.classList.toggle('is-open', !expanded);
  });
  navigation.querySelectorAll('a').forEach(link => link.addEventListener('click', () => {
    navigation.classList.remove('is-open');
    menuButton.setAttribute('aria-expanded', 'false');
  }));

  const copyCitation = document.querySelector('#copy-citation');
  copyCitation.addEventListener('click', async () => {
    const citation = document.querySelector('#bibtex-citation').textContent;
    const status = document.querySelector('#copy-citation-status');
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(citation);
      } else {
        const field = document.createElement('textarea');
        field.value = citation;
        field.setAttribute('readonly', '');
        field.style.cssText = 'position:fixed;left:-9999px;top:0';
        document.body.append(field);
        field.select();
        let copied;
        try {
          copied = document.execCommand('copy');
        } finally {
          field.remove();
          copyCitation.focus();
        }
        if (!copied) throw new Error('Clipboard unavailable');
      }
      status.textContent = 'Citation copied!';
    } catch {
      status.textContent = 'Unable to copy automatically. Select and copy the citation above.';
    }
  });

  const dialog = document.querySelector('#figure-dialog');
  document.querySelectorAll('[data-zoom]').forEach(button => button.addEventListener('click', () => {
    const image = document.querySelector('#figure-dialog-image');
    image.src = button.dataset.zoom;
    image.alt = button.dataset.caption;
    document.querySelector('#figure-dialog-caption').textContent = button.dataset.caption;
    dialog.showModal();
  }));
  document.querySelector('#close-figure').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) {
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    }
  });
})();
