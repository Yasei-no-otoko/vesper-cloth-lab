const compactLayout = '(max-height: 559px), (max-aspect-ratio: 11/10), (max-width: 820px) and (min-height: 560px)';
const thousandths = x => Math.round(Math.min(1, Math.max(0, x)) * 1000);

export function createUI(onAction) {
  const byId = id => document.getElementById(id);
  const root = byId('cloth-lab'), hud = byId('hud'), studio = byId('studio');
  const startup = byId('startup'), message = byId('message'), retry = byId('retry');
  const boxers = byId('boxers'), shirt = byId('shirt'), toggle = byId('toggle');
  const travel = byId('travel'), position = byId('position'), stage = byId('stage');
  const colors = [...hud.querySelectorAll('[data-color]')];
  const options = [...hud.querySelectorAll('[data-option]')].map(button => ({ button, name: button.dataset.option }));
  const cycle = byId('cycle'), more = byId('more'), guide = byId('guide');
  const restore = byId('restore'), scale = byId('scale');
  const mode = byId('mode'), fps = byId('fps');
  const compact = matchMedia(compactLayout), touch = matchMedia('(pointer: coarse)');
  let clean = new URLSearchParams(location.search).get('clean') === '1';
  let loaded = false, expanded = false, nextRate = 0;
  // Cache only the displayed values, so a simulation step need not touch the DOM.
  const last = {};

  function expand(open) {
    if (open === expanded) return;
    expanded = open;
    hud.classList.toggle('expanded', open);
    more.setAttribute('aria-expanded', String(open));
    more.setAttribute('aria-label', open ? 'Close controls' : 'More controls');
    more.querySelector('use').setAttribute('href', open ? '#i-close' : '#i-options');
    more.querySelector('span').textContent = open ? 'Close' : 'Controls';
    byId('deck').scrollTop = 0;
  }

  function visibility() {
    if (!loaded || last.hidden) expand(false);
    hud.hidden = !loaded || !!last.hidden;
    restore.hidden = !loaded || !last.hidden || clean;
    startup.hidden = loaded;
  }

  function loading(text = 'Preparing the simulation…') {
    loaded = false;
    message.textContent = text;
    startup.classList.remove('failed');
    retry.hidden = true;
    visibility();
  }

  function error(text) {
    loading(text || 'The simulation could not start.');
    startup.classList.add('failed');
    retry.hidden = false;
  }

  function ready() {
    loaded = true;
    visibility();
  }

  function hint() {
    guide.classList.toggle('waiting', !!last.waiting);
    if (last.waiting) {
      guide.textContent = last.shirt ? 'Waiting for boxers to clear' : 'Waiting for shirt to clear';
    } else if (compact.matches) {
      guide.textContent = touch.matches
        ? 'Pull fabric · Orbit on background · Pinch to zoom'
        : 'Pull fabric · Right-drag to orbit · Scroll to zoom';
    } else {
      guide.textContent = last.shirt ? 'Drag the collar up or down' : 'Drag the waistband up or down';
    }
  }

  compact.addEventListener('change', () => { expand(false); hint(); });
  touch.addEventListener('change', hint);
  retry.addEventListener('click', () => location.reload());
  boxers.addEventListener('click', () => onAction('shirt', false));
  shirt.addEventListener('click', () => onAction('shirt', true));
  toggle.addEventListener('click', () => { expand(false); onAction('toggle'); });
  cycle.addEventListener('click', () => { expand(false); onAction('cycle', !last.cycling); });
  byId('reset').addEventListener('click', () => { expand(false); onAction('reset'); });
  byId('hide').addEventListener('click', () => onAction('hidden', true));
  restore.addEventListener('click', () => onAction('hidden', false));
  more.addEventListener('click', () => expand(!expanded));
  studio.addEventListener('pointerdown', () => expand(false), { passive: true });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && expanded) {
      expand(false);
      more.focus({ preventScroll: true });
    }
  });
  position.addEventListener('input', () => {
    const value = position.valueAsNumber;
    // The ring tracks the requested position while the dot follows the fabric.
    requestPosition(value);
    onAction('travel', value / 1000);
  });
  for (const button of colors) {
    button.addEventListener('click', () => onAction('style', Number(button.dataset.color)));
  }
  for (const { button, name } of options) {
    button.addEventListener('click', () => {
      if (name === 'full') expand(false);
      onAction(name, !last[name]);
    });
  }

  function requestPosition(value) {
    if (last.target === value) return;
    last.target = value;
    travel.style.setProperty('--target', value / 10 + '%');
    if (position.valueAsNumber !== value) position.valueAsNumber = value;
    position.setAttribute('aria-valuetext', value === 0 ? 'On' : value === 1000 ? 'Off' : value / 10 + '% off');
  }

  function update(state) {
    if (last.dragging !== !!state.dragging) {
      last.dragging = !!state.dragging;
      root.classList.toggle('dragging', last.dragging);
    }
    if (last.hidden !== !!state.hidden) {
      if (last.hidden && !state.hidden) clean = false;
      last.hidden = !!state.hidden;
      visibility();
    }
    if (last.hidden) return;
    const upper = !!state.shirt;
    const value = thousandths(upper ? state.shirtTravel : state.travel);
    const goal = upper ? state.shirtTarget : state.target;
    const target = thousandths(goal);
    const waiting = !!(upper ? state.shirtWaiting : state.boxersWaiting);
    const style = upper ? state.shirtStyle : state.style;
    const selectedChanged = upper !== last.shirt;
    if (selectedChanged) {
      last.shirt = upper;
      boxers.setAttribute('aria-pressed', String(!upper));
      shirt.setAttribute('aria-pressed', String(upper));
      position.setAttribute('aria-label', upper ? 'Shirt removal progress' : 'Boxers removal progress');
    }
    if (selectedChanged || waiting !== last.waiting) {
      last.waiting = waiting;
      hint();
    }
    if (selectedChanged || last.dress !== (goal > .5)) {
      last.dress = goal > .5;
      toggle.querySelector('span').textContent = (last.dress ? 'Put on ' : 'Take off ') + (upper ? 'shirt' : 'boxers');
    }
    if (style !== last.style) {
      last.style = style;
      for (const button of colors) button.setAttribute('aria-pressed', String(Number(button.dataset.color) === style));
    }
    if (value !== last.value) {
      last.value = value;
      travel.style.setProperty('--value', value / 10 + '%');
      const percent = Math.round(value / 10);
      if (percent !== last.percent) {
        last.percent = percent;
        stage.textContent = percent === 0 || percent === 100 ? '' : percent + '%';
      }
    }
    requestPosition(target);
    const moving = Math.abs(target - value) > 8;
    if (moving !== last.moving) {
      last.moving = moving;
      travel.classList.toggle('moving', moving);
    }
    for (const { button, name } of options) {
      if (last[name] === !!state[name]) continue;
      last[name] = !!state[name];
      button.setAttribute('aria-checked', String(last[name]));
      if (name === 'stress') scale.hidden = !last.stress;
    }
    if (last.cycling !== !!state.cycling) {
      last.cycling = !!state.cycling;
      cycle.querySelector('use').setAttribute('href', last.cycling ? '#i-pause' : '#i-play');
      cycle.querySelector('span').textContent = last.cycling ? 'Pause sleeve demo' : 'Play sleeve demo';
    }
    if (state.mode !== last.mode) {
      last.mode = state.mode;
      mode.textContent = state.mode || 'WebGPU';
    }
    const now = performance.now();
    if (now >= nextRate) {
      nextRate = now + 400;
      const rate = state.fps > 0 ? Math.max(1, Math.round(state.fps)) : '—';
      if (last.rate !== rate) {
        last.rate = rate;
        fps.textContent = rate;
      }
    }
  }

  return { update, loading, error, ready };
}
