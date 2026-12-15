// Observe Streamlit rerenders. Only URLs already validated by the Python mapper are used.
(() => {
  if (window.bookwiseCoverWatch) return;
  const selector = 'img.cover-photo';
  function bind(image) {
    if (image.dataset.bound) return;
    image.dataset.bound = '1';
    const jacket = image.closest('.jacket');
    const next = (image.dataset.next || '').split('|').filter(Boolean);
    function failed() {
      if (next.length) {
        image.src = next.shift();
      } else {
        jacket.dataset.state = 'unavailable';
      }
    }
    function loaded() {
      if (Math.min(image.naturalWidth, image.naturalHeight) < 10) return failed();
      jacket.dataset.state = 'ready';
    }
    image.addEventListener('load', loaded);
    image.addEventListener('error', failed);
    if (image.complete) loaded();
  }
  const scan = () => document.querySelectorAll(selector + ':not([data-bound])').forEach(bind);
  window.bookwiseCoverWatch = new MutationObserver(scan);
  window.bookwiseCoverWatch.observe(document.body, {subtree: true, childList: true});
  scan();
})();
