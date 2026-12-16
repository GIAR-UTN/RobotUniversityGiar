// Every panel folds, in Operation and in Training, with the same button at its top right.
// Folded, only its title line stays. Remembered per panel in this browser.
// A new panel gets it for free: a .panel-section with a .section-head, or a .lab-sec with its
// title first (an <h3>, or any element marked data-fold-head).
(() => {
  const KEY = 'giar.folds.v1';
  let folded = {};
  try { folded = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { /* nothing remembered */ }

  function add(sec) {
    const head = sec.querySelector(':scope > .section-head, :scope > [data-fold-head], :scope > h3');
    const key = sec.dataset.section || sec.id;
    if (!head || !key || sec.querySelector('.fold-btn')) return;
    const name = (head.querySelector('h2') || head).firstChild.textContent.trim();
    const title = sec.dataset.foldName || name || key;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'fold-btn';
    head.classList.add('fold-head'); sec.classList.add('foldable');
    const show = () => {
      const on = !!folded[key];
      sec.classList.toggle('folded', on);
      b.textContent = on ? '▸' : '▾';
      b.title = on ? 'Open this panel' : 'Fold this panel';
      b.setAttribute('aria-expanded', String(!on));
      b.setAttribute('aria-label', `${on ? 'Open' : 'Fold'} ${title}`);
    };
    b.onclick = () => {
      if (folded[key]) delete folded[key]; else folded[key] = 1;
      try { localStorage.setItem(KEY, JSON.stringify(folded)); } catch (e) { /* private window */ }
      show();
      window.dispatchEvent(new Event('resize')); // charts sized in pixels draw again
    };
    head.appendChild(b);
    show();
  }
  document.querySelectorAll('.panel-section, .lab-sec, [data-foldable]').forEach(add);
})();
