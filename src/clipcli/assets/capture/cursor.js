/*
 * Synthetic cursor for scripted screen recordings.
 *
 * Playwright's real pointer is invisible to `recordVideo`, and teleporting it
 * between elements reads as a jump cut. This injects an SVG pointer into the
 * page and eases it along a shallow arc, so a recorded interaction looks like a
 * person driving the product rather than a test runner. clipcli's capture
 * engine injects it and calls into `window.__clipcliCursor`.
 */
(() => {
  if (window.__clipcliCursor) return;
  const svg = `<svg width="26" height="30" viewBox="0 0 26 30" xmlns="http://www.w3.org/2000/svg">
    <path d="M2 2 L2 22 L7.5 17 L11 25.5 L15 24 L11.5 15.5 L19 15.5 Z"
          fill="#ffffff" stroke="#0E1B33" stroke-width="1.6" stroke-linejoin="round"/>
  </svg>`;
  const el = document.createElement('div');
  el.id = '__clipcli-cursor';
  el.innerHTML = svg;
  Object.assign(el.style, {
    position: 'fixed', left: '0px', top: '0px', zIndex: '2147483647',
    pointerEvents: 'none', transform: 'translate(-2px,-2px)',
    filter: 'drop-shadow(0 2px 4px rgba(14,27,51,.35))', opacity: '0',
    transition: 'opacity .25s ease'
  });
  document.body.appendChild(el);

  const ring = document.createElement('div');
  ring.id = '__clipcli-cursor-ring';
  Object.assign(ring.style, {
    position: 'fixed', left: '0px', top: '0px', width: '0px', height: '0px',
    borderRadius: '50%', border: '2px solid rgba(0,150,143,.9)',
    zIndex: '2147483646', pointerEvents: 'none', opacity: '0',
    transform: 'translate(-50%,-50%)'
  });
  document.body.appendChild(ring);

  const state = { x: 40, y: 40 };
  const place = () => {
    el.style.left = state.x + 'px';
    el.style.top = state.y + 'px';
    ring.style.left = state.x + 'px';
    ring.style.top = state.y + 'px';
  };
  place();

  // easeInOutCubic: slow start, quick middle, soft landing — the shape a hand makes.
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

  window.__clipcliCursor = {
    show() { el.style.opacity = '1'; },
    hide() { el.style.opacity = '0'; },
    at() { return { x: state.x, y: state.y }; },
    moveTo(tx, ty, ms) {
      return new Promise((resolve) => {
        const sx = state.x, sy = state.y;
        const dist = Math.hypot(tx - sx, ty - sy);
        const dur = ms ?? Math.min(1100, Math.max(320, dist * 1.15));
        // Bow the path perpendicular to the travel direction; straight lines
        // between two points are the tell-tale sign of an automated pointer.
        const bow = Math.min(60, dist * 0.14);
        const nx = -(ty - sy) / (dist || 1), ny = (tx - sx) / (dist || 1);
        const t0 = performance.now();
        const step = (now) => {
          const p = Math.min(1, (now - t0) / dur);
          const e = ease(p);
          const arc = Math.sin(p * Math.PI) * bow;
          state.x = sx + (tx - sx) * e + nx * arc;
          state.y = sy + (ty - sy) * e + ny * arc;
          place();
          if (p < 1) requestAnimationFrame(step); else resolve();
        };
        requestAnimationFrame(step);
      });
    },
    ripple() {
      return new Promise((resolve) => {
        const t0 = performance.now();
        const dur = 420;
        const step = (now) => {
          const p = Math.min(1, (now - t0) / dur);
          const size = 8 + p * 46;
          ring.style.width = size + 'px';
          ring.style.height = size + 'px';
          ring.style.opacity = String(1 - p);
          if (p < 1) requestAnimationFrame(step);
          else { ring.style.opacity = '0'; resolve(); }
        };
        requestAnimationFrame(step);
      });
    }
  };
})();
