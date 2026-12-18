// The reader's tools: zoom, and the page you are on. The pages read
// without it; it only adds to them.
(function () {
  'use strict';
  var pages = document.getElementById('pages');
  var tools = document.getElementById('tools');
  if (!pages || !tools) return;

  var figs = Array.prototype.slice.call(pages.querySelectorAll('.page'));
  var rail = document.getElementById('rail');
  var thumbs = rail ? Array.prototype.slice.call(rail.querySelectorAll('a')) : [];
  var current = document.getElementById('current');
  var shown = document.getElementById('zoom');
  var steps = [0.5, 0.67, 0.75, 0.9, 1, 1.25, 1.5, 2, 2.5, 3];
  var fit = steps.indexOf(1);
  var z = fit;
  tools.hidden = false;

  function zoom(i) {
    z = Math.max(0, Math.min(steps.length - 1, i));
    pages.style.setProperty('--zoom', String(steps[z]));
    shown.textContent = Math.round(steps[z] * 100) + '%';
  }

  tools.addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('button[data-zoom]') : null;
    if (!b) return;
    var k = b.getAttribute('data-zoom');
    zoom(k === 'in' ? z + 1 : k === 'out' ? z - 1 : fit);
  });

  document.addEventListener('keydown', function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (e.key === '+' || e.key === '=') zoom(z + 1);
    else if (e.key === '-' || e.key === '_') zoom(z - 1);
    else if (e.key === '0') zoom(fit);
    else return;
    e.preventDefault();
  });

  // the page you are on: the last whose top has passed a third of the way down
  var last = -1;
  var queued = false;
  function mark() {
    queued = false;
    var line = window.innerHeight / 3;
    var n = 0;
    for (var i = 0; i < figs.length; i++) {
      if (figs[i].getBoundingClientRect().top <= line) n = i;
      else break;
    }
    if (n === last) return;
    last = n;
    current.textContent = String(n + 1);
    thumbs.forEach(function (a, i) {
      if (i === n) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    var a = thumbs[n];
    if (a && rail.scrollHeight > rail.clientHeight) {
      var top = a.offsetTop - rail.offsetTop;
      if (top < rail.scrollTop || top + a.offsetHeight > rail.scrollTop + rail.clientHeight) {
        rail.scrollTop = top - (rail.clientHeight - a.offsetHeight) / 2;
      }
    }
  }
  function queue() {
    if (!queued) {
      queued = true;
      window.requestAnimationFrame(mark);
    }
  }
  window.addEventListener('scroll', queue, { passive: true });
  window.addEventListener('resize', queue);
  mark();
})();
