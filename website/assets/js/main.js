(() => {
  'use strict';
  const data = window.PUNCTUM_DATA;
  const exampleVideo = document.querySelector('#example-video');
  const examplePanel = document.querySelector('#example-panel');
  const explorerPanel = document.querySelector('#example-explorer');
  const primaryTabs = document.querySelector('.example-primary-tabs');
  const secondaryTabs = document.querySelector('#example-subtabs');
  const reviewFields = {Question: 'Question wording', Choice: 'Answer options', Answer: 'Correct answer', Timestamp: 'Evidence interval', Modality: 'Modality label'};
  const typeName = type => type === 'Context-Understanding' ? 'Contextual-Understanding' : type;
  const groups = {
    modality: {label: 'modality', values: ['Audio', 'Visual', 'Audio-Visual'], matches: (example, value) => example.modality === value},
    type: {label: 'question type', values: ['Temporal-Order', 'Causal-Reasoning', 'Relational-Reasoning', 'Contextual-Understanding', 'Event-Recognition'], matches: (example, value) => typeName(example.type) === value},
    review: {label: 'review revision', values: Object.keys(reviewFields), matches: (example, value) => example.review?.field === value},
  };
  let currentGroup = 'modality';
  let currentFilter = 'Audio';
  let currentExample = 0;

  function bindTabKeys(container) {
    container.addEventListener('keydown', event => {
      const tabs = [...container.querySelectorAll('[role="tab"]')];
      const index = tabs.indexOf(document.activeElement);
      if (index < 0) return;
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        tabs[next].focus();
        tabs[next].click();
      }
    });
  }

  function reviewValue(container, record, field) {
    container.replaceChildren();
    const value = record[field];
    if (Array.isArray(value)) {
      const list = document.createElement('ul');
      value.forEach(text => {
        const item = document.createElement('li');
        item.textContent = text;
        list.append(item);
      });
      container.append(list);
    } else {
      const paragraph = document.createElement('p');
      paragraph.textContent = field === 'Answer' ? record.Choice.find(choice => choice.startsWith(value + '.')) || value : value;
      container.append(paragraph);
    }
  }

  function renderExample() {
    const matches = data.examples.filter(example => groups[currentGroup].matches(example, currentFilter));
    const example = matches[currentExample];
    if (!example || typeof example.video !== 'string' || !example.video.trim()) {
      exampleVideo.pause();
      exampleVideo.removeAttribute('src');
      exampleVideo.load();
      return;
    }
    const reviewing = currentGroup === 'review';
    const annotation = reviewing ? {
      question: example.review.after.Question, choices: example.review.after.Choice,
      answer: example.review.after.Answer, timestamp: example.review.after.Timestamp,
      modality: example.review.after.Modality, type: example.type,
    } : example;
    exampleVideo.pause();
    if (exampleVideo.getAttribute('src') !== example.video) {
      exampleVideo.src = example.video;
      if (typeof example.poster === 'string') exampleVideo.poster = example.poster;
      else exampleVideo.removeAttribute('poster');
      exampleVideo.load();
    }
    exampleVideo.setAttribute('aria-label', `${annotation.modality} ${typeName(annotation.type)} evidence video`);
    document.querySelector('#example-split').textContent = ['Training set', 'PunctumOmni Train', 'PunctumOmni Training'].includes(example.split) ? 'PunctumOmni Training' : example.split;
    document.querySelector('#example-modality').textContent = `Modality: ${annotation.modality}`;
    document.querySelector('#example-type').textContent = `Question type: ${typeName(annotation.type)}`;
    document.querySelector('#example-modality').hidden = currentGroup === 'modality';
    document.querySelector('#example-type').hidden = currentGroup === 'type';
    document.querySelector('#example-evidence').textContent = `Timestamp: [${annotation.timestamp}]`;
    document.querySelector('#example-question').textContent = annotation.question;
    document.querySelector('#example-choices').replaceChildren(...annotation.choices.map(choice => {
      const item = document.createElement('li');
      item.textContent = choice;
      if (choice.startsWith(annotation.answer + '.')) item.className = 'correct';
      return item;
    }));
    document.querySelector('#example-navigation').hidden = matches.length <= 1;
    document.querySelector('#example-index').textContent = `${currentExample + 1} of ${matches.length}`;
    document.querySelector('#example-previous').disabled = currentExample === 0;
    document.querySelector('#example-next').disabled = currentExample === matches.length - 1;
    document.querySelector('#example-review').hidden = !reviewing;
    if (reviewing) {
      document.querySelector('#example-review-title').textContent = example.review.label;
      reviewValue(document.querySelector('#review-before-value'), example.review.before, example.review.field);
      reviewValue(document.querySelector('#review-after-value'), example.review.after, example.review.field);
      const other = document.querySelector('#review-other-changes');
      other.hidden = !example.review.alsoChanged.length;
      other.textContent = example.review.alsoChanged.length ? `Also revised: ${example.review.alsoChanged.join(', ')}.` : '';
    }
    [...secondaryTabs.children].forEach(tab => {
      const selected = tab.dataset.filter === currentFilter;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected) examplePanel.setAttribute('aria-labelledby', tab.id);
    });
  }

  function renderFilters() {
    secondaryTabs.setAttribute('aria-label', `Select ${groups[currentGroup].label}`);
    secondaryTabs.replaceChildren(...groups[currentGroup].values.map((value, index) => {
      const tab = document.createElement('button');
      tab.type = 'button';
      tab.id = `example-filter-${currentGroup}-${index}`;
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-controls', 'example-panel');
      tab.dataset.filter = value;
      tab.textContent = currentGroup === 'review' ? reviewFields[value] : value;
      tab.addEventListener('click', () => {
        currentFilter = value;
        currentExample = 0;
        renderExample();
      });
      return tab;
    }));
    renderExample();
  }

  if (exampleVideo && primaryTabs && secondaryTabs) {
    primaryTabs.querySelectorAll('[data-group]').forEach(tab => tab.addEventListener('click', () => {
      currentGroup = tab.dataset.group;
      currentFilter = groups[currentGroup].values[0];
      currentExample = 0;
      primaryTabs.querySelectorAll('[data-group]').forEach(button => {
        const selected = button === tab;
        button.setAttribute('aria-selected', String(selected));
        button.tabIndex = selected ? 0 : -1;
      });
      explorerPanel.setAttribute('aria-labelledby', tab.id);
      renderFilters();
    }));
    document.querySelector('#example-previous').addEventListener('click', () => { currentExample--; renderExample(); });
    document.querySelector('#example-next').addEventListener('click', () => { currentExample++; renderExample(); });
    bindTabKeys(primaryTabs);
    bindTabKeys(secondaryTabs);
    renderFilters();
  }

  const benchmarkTabs = document.querySelector('.benchmark-breakdown-tabs');
  const breakdownMetric = document.querySelector('#breakdown-metric');
  const overallModels = [...document.querySelectorAll('#bench-panel-overall tbody tr')].map(row => ({
    model: row.querySelector('th').textContent.trim(),
    url: row.querySelector('th a')?.href,
    ours: row.classList.contains('ours'),
  }));
  function renderBreakdowns() {
    const metric = breakdownMetric.value;
    for (const mode of ['type', 'modality']) {
      const labels = mode === 'type' ? data.breakdowns.types : data.breakdowns.modalities;
      const table = document.querySelector(`#${mode}-breakdown-table`);
      const header = document.createElement('tr');
      ['Model', 'Overall', ...labels].forEach(label => {
        const cell = document.createElement('th');
        cell.scope = 'col';
        cell.textContent = label;
        header.append(cell);
      });
      table.tHead.replaceChildren(header);
      const scores = overallModels.map(row => {
        const overall = data.leaderboard.find(model => model.model === row.model);
        return [overall ? overall[metric === 'mIoU' ? 'miou' : 'joint'] : null,
          ...(data.breakdowns.models[row.model]?.[mode][metric] || labels.map(() => null))];
      });
      const maxima = [0, ...labels.map(() => 0)].map((_, index) => Math.max(...scores.map(values => values[index] ?? -Infinity)));
      table.tBodies[0].replaceChildren(...overallModels.map((row, rowIndex) => {
        const tr = document.createElement('tr');
        if (row.ours) tr.className = 'ours';
        const name = document.createElement('th');
        name.scope = 'row';
        const link = document.createElement(row.url ? 'a' : 'span');
        if (row.url) link.href = row.url;
        link.textContent = row.model;
        name.append(link);
        tr.append(name);
        scores[rowIndex].forEach((value, index) => {
          const cell = document.createElement('td');
          if (value === null) cell.textContent = '—';
          else {
            const score = document.createElement('span');
            score.className = 'decimal-score' + (value.toFixed(2) === maxima[index].toFixed(2) ? ' best' : '');
            const [integer, fraction] = value.toFixed(2).split('.');
            const left = document.createElement('span');
            left.className = 'decimal-integer';
            left.textContent = integer;
            const right = document.createElement('span');
            right.className = 'decimal-fraction';
            right.textContent = '.' + fraction;
            score.append(left, right);
            cell.append(score);
          }
          tr.append(cell);
        });
        return scores[rowIndex].every(value => value === null) ? null : tr;
      }).filter(Boolean));
    }
  }
  benchmarkTabs.querySelectorAll('[role="tab"]').forEach(tab => tab.addEventListener('click', () => {
    benchmarkTabs.querySelectorAll('[role="tab"]').forEach(candidate => {
      const selected = candidate === tab;
      candidate.setAttribute('aria-selected', String(selected));
      candidate.tabIndex = selected ? 0 : -1;
      document.getElementById(candidate.getAttribute('aria-controls')).hidden = !selected;
    });
    const overall = tab.id === 'bench-tab-overall';
    document.querySelector('.breakdown-metric-control').hidden = overall;
    document.querySelector('#breakdown-note').hidden = overall;
  }));
  bindTabKeys(benchmarkTabs);
  breakdownMetric.addEventListener('change', renderBreakdowns);
  renderBreakdowns();

  const leaderboardBody = document.querySelector('#leaderboard-body');
  const leaderboardType = document.querySelector('#leaderboard-type');
  const leaderboardInput = document.querySelector('#leaderboard-input');
  let leaderboardMetric = 'joint';
  let leaderboardDescending = true;
  function renderLeaderboard() {
    const rows = data.leaderboard.filter(row =>
      (leaderboardType.value === 'all' || row.type === leaderboardType.value) &&
      (leaderboardInput.value === 'all' || row.input === leaderboardInput.value));
    const ranked = rows.filter(row => row[leaderboardMetric] !== null)
      .sort((a, b) => b[leaderboardMetric] - a[leaderboardMetric] || a.model.localeCompare(b.model));
    const chartRows = ranked.slice(0, 10);
    document.querySelector('#leaderboard-chart-title').textContent = `Top ${chartRows.length} · ${leaderboardMetric === 'joint' ? 'Joint@0.5' : 'mIoU'}`;
    const chart = document.querySelector('#leaderboard-chart-bars');
    const chartMaximum = Math.max(1, ...chartRows.map(row => row[leaderboardMetric]));
    chart.replaceChildren(...chartRows.map(row => {
      const item = document.createElement('div');
      item.className = 'leaderboard-chart-row ' + (row.type === 'Proprietary' ? 'proprietary' : 'open-weights');
      item.setAttribute('role', 'listitem');
      const label = document.createElement('span');
      label.className = 'leaderboard-chart-label';
      label.textContent = row.model;
      const track = document.createElement('div');
      track.className = 'leaderboard-chart-track';
      track.setAttribute('aria-hidden', 'true');
      const bar = document.createElement('div');
      bar.className = 'leaderboard-chart-bar';
      const height = `${100 * row[leaderboardMetric] / chartMaximum}%`;
      bar.style.height = height;
      track.style.setProperty('--bar-height', height);
      track.append(bar);
      const score = document.createElement('span');
      score.className = 'leaderboard-chart-score';
      score.textContent = row[leaderboardMetric].toFixed(2) + '%';
      track.append(score);
      item.append(track, label);
      return item;
    }));
    chart.hidden = !chartRows.length;
    if (!chartRows.length) document.querySelector('#leaderboard-chart-title').textContent = 'No ranked models match these filters';
    const ranks = new Map();
    ranked.forEach((row, index) => {
      ranks.set(row.model, index && row[leaderboardMetric] === ranked[index - 1][leaderboardMetric]
        ? ranks.get(ranked[index - 1].model) : index + 1);
    });
    if (!leaderboardDescending) ranked.reverse();
    const ordered = [...ranked, ...rows.filter(row => row[leaderboardMetric] === null).sort((a, b) => a.model.localeCompare(b.model))];
    leaderboardBody.replaceChildren(...ordered.map(row => {
      const tr = document.createElement('tr');
      const rank = document.createElement('td');
      rank.textContent = ranks.get(row.model) || '—';
      tr.append(rank);
      const model = document.createElement('th');
      model.scope = 'row';
      const link = document.createElement('a');
      link.href = row.url;
      link.textContent = row.model;
      model.append(link);
      tr.append(model);
      [row.size, row.input, row.miou, row.joint].forEach((value, index) => {
        const cell = document.createElement('td');
        if (index >= 2 && value !== null) {
          const [integer, fraction] = value.toFixed(2).split('.');
          const score = document.createElement('span');
          score.className = 'decimal-score';
          const left = document.createElement('span');
          left.className = 'decimal-integer';
          left.textContent = integer;
          const right = document.createElement('span');
          right.className = 'decimal-fraction';
          right.textContent = '.' + fraction;
          score.append(left, right);
          cell.append(score);
        } else cell.textContent = value === null ? '—' : value;
        tr.append(cell);
      });
      return tr;
    }));
    if (!rows.length) {
      const row = document.createElement('tr');
      const cell = document.createElement('td');
      cell.colSpan = 6;
      cell.textContent = 'No models match these filters.';
      row.append(cell);
      leaderboardBody.append(row);
    }
    document.querySelector('#leaderboard-status').textContent = `${rows.length} models · Ranked by ${leaderboardMetric === 'joint' ? 'Joint@0.5' : 'mIoU'} (${leaderboardDescending ? 'highest first' : 'lowest first'})`;
    document.querySelectorAll('[data-leaderboard-sort]').forEach(header => {
      const active = header.dataset.leaderboardSort === leaderboardMetric;
      header.setAttribute('aria-sort', active ? (leaderboardDescending ? 'descending' : 'ascending') : 'none');
      header.querySelector('span').textContent = active ? (leaderboardDescending ? '↓' : '↑') : '↕';
    });
  }
  leaderboardType.addEventListener('change', renderLeaderboard);
  leaderboardInput.addEventListener('change', renderLeaderboard);
  document.querySelectorAll('[data-leaderboard-sort] button').forEach(button => button.addEventListener('click', () => {
    const metric = button.parentElement.dataset.leaderboardSort;
    leaderboardDescending = metric === leaderboardMetric ? !leaderboardDescending : true;
    leaderboardMetric = metric;
    renderLeaderboard();
  }));
  renderLeaderboard();

  const menuButton = document.querySelector('.menu-toggle');
  const resultTabs = document.querySelector('.results-tabs');
  resultTabs.querySelectorAll('[role="tab"]').forEach(tab => {
    tab.addEventListener('click', () => {
      resultTabs.querySelectorAll('[role="tab"]').forEach(candidate => {
        const selected = candidate === tab;
        candidate.setAttribute('aria-selected', String(selected));
        candidate.tabIndex = selected ? 0 : -1;
        document.getElementById(candidate.getAttribute('aria-controls')).hidden = !selected;
      });
    });
  });
  bindTabKeys(resultTabs);

  const navigation = document.querySelector('#main-nav');

  const sectionLinks = [...navigation.querySelectorAll('a[href^="#"]:not([hidden])')];
  const navigationSections = sectionLinks.map(link => document.querySelector(link.getAttribute('href')));
  let navigationFrame = false;
  function updateActiveSection() {
    const offset = document.querySelector('.site-header').offsetHeight + 100;
    let activeIndex = 0;
    navigationSections.forEach((section, index) => {
      if (section.getBoundingClientRect().top <= offset) activeIndex = index;
    });
    sectionLinks.forEach((link, index) => {
      if (index === activeIndex) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
    navigationFrame = false;
  }
  window.addEventListener('scroll', () => {
    if (!navigationFrame) {
      navigationFrame = true;
      requestAnimationFrame(updateActiveSection);
    }
  }, {passive: true});
  window.addEventListener('resize', updateActiveSection);
  updateActiveSection();

  menuButton.addEventListener('click', () => {
    const expanded = menuButton.getAttribute('aria-expanded') === 'true';
    menuButton.setAttribute('aria-expanded', String(!expanded));
    navigation.classList.toggle('is-open', !expanded);
  });
  navigation.querySelectorAll('a').forEach(link => link.addEventListener('click', () => {
    navigation.classList.remove('is-open');
    menuButton.setAttribute('aria-expanded', 'false');
  }));

  const statisticsStrip = document.querySelector('#statistics-strip');
  const previousStatistic = document.querySelector('#statistics-previous');
  const nextStatistic = document.querySelector('#statistics-next');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  function updateStatisticsControls() {
    previousStatistic.disabled = statisticsStrip.scrollLeft <= 2;
    nextStatistic.disabled = statisticsStrip.scrollLeft + statisticsStrip.clientWidth >= statisticsStrip.scrollWidth - 2;
  }
  function scrollStatistics(direction) {
    const card = statisticsStrip.querySelector('.statistics-card');
    const gap = parseFloat(getComputedStyle(statisticsStrip).gap) || 0;
    statisticsStrip.scrollBy({left: direction * (card.getBoundingClientRect().width + gap), behavior: reducedMotion.matches ? 'instant' : 'smooth'});
  }
  previousStatistic.addEventListener('click', () => scrollStatistics(-1));
  nextStatistic.addEventListener('click', () => scrollStatistics(1));
  statisticsStrip.addEventListener('scroll', updateStatisticsControls, {passive: true});
  window.addEventListener('resize', updateStatisticsControls);
  statisticsStrip.addEventListener('keydown', event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      scrollStatistics(event.key === 'ArrowLeft' ? -1 : 1);
    }
  });
  updateStatisticsControls();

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
