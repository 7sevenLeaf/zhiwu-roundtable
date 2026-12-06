const swipeThreshold = 10;
const keyDirections = {
  ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
  PageUp: [0, -1], PageDown: [0, 1], Home: [0, -1], End: [0, 1],
};

export function watchTimelineGestures(scroll, { onBrowse, onRelease }) {
  let touch;
  let mouse;
  let suppressClickUntil = 0;
  const position = () => ({ left: scroll.scrollLeft, top: scroll.scrollTop });
  const canMove = ({ left, top }, dx, dy) =>
    (dx < 0 && left > 0) || (dx > 0 && left < scroll.scrollWidth - scroll.clientWidth - 1)
    || (dy < 0 && top > 0) || (dy > 0 && top < scroll.scrollHeight - scroll.clientHeight - 1);

  scroll.addEventListener('wheel', event => {
    if (event.ctrlKey) return;
    const dx = event.shiftKey && !event.deltaX ? event.deltaY : event.deltaX;
    const dy = event.shiftKey && !event.deltaX ? 0 : event.deltaY;
    if (canMove(position(), dx, dy)) onBrowse();
  }, { passive: true });
  scroll.addEventListener('keydown', event => {
    const direction = event.key === ' ' && event.target === scroll
      ? [0, event.shiftKey ? -1 : 1] : keyDirections[event.key];
    if (direction && canMove(position(), ...direction)) onBrowse();
  });

  scroll.addEventListener('touchstart', event => {
    if (touch || event.touches.length !== 1) return;
    const finger = event.changedTouches[0];
    touch = { id: finger.identifier, x: finger.clientX, y: finger.clientY, start: position(), moved: false };
  }, { passive: true });
  scroll.addEventListener('touchmove', event => {
    if (!touch || touch.moved || event.touches.length !== 1) return;
    const finger = Array.from(event.changedTouches).find(item => item.identifier === touch.id);
    if (!finger) return;
    const dx = touch.x - finger.clientX;
    const dy = touch.y - finger.clientY;
    if (!touch.axis) {
      if (Math.max(Math.abs(dx), Math.abs(dy)) < swipeThreshold) return;
      touch.axis = Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y';
    }
    if (!canMove(touch.start, touch.axis === 'x' ? dx : 0, touch.axis === 'y' ? dy : 0)) return;
    touch.moved = true;
    onBrowse();
  }, { passive: true });
  function finishTouch(event) {
    if (!touch || !Array.from(event.changedTouches).some(item => item.identifier === touch.id)) return;
    touch = null;
    onRelease();
  }
  scroll.addEventListener('touchend', finishTouch, { passive: true });
  scroll.addEventListener('touchcancel', finishTouch, { passive: true });

  scroll.addEventListener('pointerdown', event => {
    if (event.pointerType !== 'mouse' || event.button !== 0) return;
    const rect = scroll.getBoundingClientRect();
    const scrollbar = event.target === scroll
      && (event.clientX - rect.left >= scroll.clientWidth || event.clientY - rect.top >= scroll.clientHeight);
    const panning = Boolean(event.target.closest('.lane-track, .axis-turn, .turn-text'));
    mouse = { id: event.pointerId, x: event.clientX, y: event.clientY, start: position(), panning, scrollbar, moved: false };
  });
  window.addEventListener('pointermove', event => {
    if (mouse?.id !== event.pointerId || !mouse.panning || !event.buttons) return;
    const dx = mouse.x - event.clientX;
    const dy = mouse.y - event.clientY;
    if (!mouse.moved) {
      if (Math.hypot(dx, dy) < swipeThreshold || !canMove(mouse.start, dx, dy)) return;
      mouse.moved = true;
      onBrowse();
      scroll.setPointerCapture(event.pointerId);
      scroll.classList.add('panning');
    }
    scroll.scrollTo({ left: mouse.start.left + dx, top: mouse.start.top + dy, behavior: 'instant' });
  });
  scroll.addEventListener('scroll', () => {
    if (!mouse?.scrollbar || mouse.moved) return;
    if (scroll.scrollLeft === mouse.start.left && scroll.scrollTop === mouse.start.top) return;
    mouse.moved = true;
    onBrowse();
  }, { passive: true });
  function finishMouse(event) {
    if (mouse?.id !== event.pointerId) return;
    if (mouse.moved && mouse.panning) suppressClickUntil = performance.now() + 250;
    mouse = null;
    scroll.classList.remove('panning');
    onRelease();
  }
  window.addEventListener('pointerup', finishMouse);
  window.addEventListener('pointercancel', finishMouse);
  scroll.addEventListener('lostpointercapture', finishMouse);
  scroll.addEventListener('click', event => {
    if (!event.detail || performance.now() > suppressClickUntil) return;
    suppressClickUntil = 0;
    event.preventDefault();
    event.stopPropagation();
  }, true);

  return () => Boolean(touch || mouse);
}
