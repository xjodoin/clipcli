/*
 * clipcli motion kit runtime.
 *
 * Two jobs only:
 *   1. Turn each element's `data-at` (seconds) into its animation-delay, and
 *      `data-for` into a duration, so a scene's choreography lives in the markup.
 *   2. Hold every animation until `window.startScene()` is called, which the
 *      renderer does only after fonts and layout have settled. Without that gate
 *      a slow first paint eats the opening of the shot and the clip starts
 *      mid-move.
 *
 * clipcli injects this after the fragment's markup, so the DOM is already parsed.
 */
(() => {
    const seconds = (value) => {
        const n = Number.parseFloat(value);
        return Number.isFinite(n) ? n : 0;
    };

    for (const el of document.querySelectorAll('[data-at]')) {
        el.style.animationDelay = `${seconds(el.dataset.at)}s`;
    }
    for (const el of document.querySelectorAll('[data-for]')) {
        el.style.animationDuration = `${seconds(el.dataset.for)}s`;
    }
    // A repeating animation (flow, pulse) needs the delay on the second name too,
    // or the loop starts before the element it belongs to has appeared.
    for (const el of document.querySelectorAll('[data-at][data-loop-at]')) {
        el.style.animationDelay = `${seconds(el.dataset.at)}s, ${seconds(el.dataset.loopAt)}s`;
    }

    /** Started by the renderer; also auto-starts when the page is opened by hand. */
    window.startScene = () => document.body.classList.add('play');
    window.__motionReady = true;

    if (!navigator.webdriver) setTimeout(window.startScene, 250);
})();
