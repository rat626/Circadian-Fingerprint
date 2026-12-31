// RingChart: a 24-hour body-clock ring. Kept in its own file so it can be restyled
// without touching the rest of the site.
//
// RingChart.render(el, {
//   phases: [{ name, color, from, to }],        // clock hours (0-24), may wrap past midnight
//   sleep:  { from, to } | null,                // usual sleep, drawn as dark track
//   events: [{ label, start, dur, color, note }],
//   low:    { hour, label } | null,             // this person's heart-rate low
//   others: [hour, ...],                        // other people's lows (small grey ticks)
//   now:    { hour },
//   center: { time, phase, phaseColor, small },
// })
(function () {
  const C = 150, R = 112, W = 11;
  const ang = h => (h / 24) * 2 * Math.PI - Math.PI / 2;            // midnight at the top, clockwise
  const pt = (h, r) => [C + r * Math.cos(ang(h)), C + r * Math.sin(ang(h))];
  const mod = h => ((h % 24) + 24) % 24;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function arc(from, to, r) {
    const span = mod(to - from) || 24;
    if (span >= 23.999) return `M ${C} ${C - r} A ${r} ${r} 0 1 1 ${C - 0.01} ${C - r}`;
    const [x0, y0] = pt(from, r), [x1, y1] = pt(from + span, r);
    return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 ${span > 12 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
  }
  const GAP = 0.12;                                                  // small gap between segments, in hours

  function render(el, o) {
    let s = `<svg viewBox="0 0 300 300" class="ring-svg" role="img" aria-label="24-hour body-clock ring">`;
    s += `<circle cx="${C}" cy="${C}" r="${R}" fill="none" stroke="#353637" stroke-width="${W}"/>`;
    for (const p of o.phases || []) {
      s += `<path d="${arc(p.from + GAP / 2, p.to - GAP / 2, R)}" fill="none" stroke="${p.color}" stroke-width="${W}" stroke-linecap="butt"><title>${esc(p.name)}</title></path>`;
    }
    if (o.sleep) {
      s += `<path d="${arc(o.sleep.from, o.sleep.to, R)}" fill="none" stroke="#2a2b2c" stroke-width="${W + 1}"><title>Usually asleep</title></path>`;
      s += `<path d="${arc(o.sleep.from, o.sleep.to, R)}" fill="none" stroke="#4a4b4c" stroke-width="1.4" stroke-dasharray="2 4"/>`;
    }
    for (const e of o.events || []) {                                  // plans sit just outside the ring
      s += `<path d="${arc(e.start, e.start + Math.max(e.dur, 0.2), R + 15)}" fill="none" stroke="${e.color}" stroke-width="5" stroke-linecap="round"><title>${esc(e.label)}: ${esc(e.note)}</title></path>`;
    }
    for (const h of [0, 6, 12, 18]) {
      const [x, y] = pt(h, R - 24);
      s += `<text x="${x.toFixed(1)}" y="${(y + 3.5).toFixed(1)}" text-anchor="middle" class="ring-tick">${["12a", "6a", "12p", "6p"][h / 6]}</text>`;
    }
    for (const h of o.others || []) {
      const [x0, y0] = pt(h, R + 7), [x1, y1] = pt(h, R + 11);
      s += `<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="#666" stroke-width="2" stroke-linecap="round"/>`;
    }
    if (o.low) {
      const [x, y] = pt(o.low.hour, R);
      s += `<circle cx="${x}" cy="${y}" r="4.6" fill="#101112" stroke="#fff" stroke-width="2"><title>${esc(o.low.label || "Heart-rate low")}</title></circle>`;
    }
    if (o.now) {
      const [x, y] = pt(o.now.hour, R);
      s += `<circle cx="${x}" cy="${y}" r="8" fill="#fff" stroke="#101112" stroke-width="3"><title>Now</title></circle>`;
    }
    const c = o.center || {};
    s += `<text x="${C}" y="${C - 2}" text-anchor="middle" class="ring-time">${esc(c.time || "")}</text>`;
    s += `<text x="${C}" y="${C + 24}" text-anchor="middle" class="ring-phase" fill="${c.phaseColor || "#42dc69"}">${esc(c.phase || "")}</text>`;
    s += `<text x="${C}" y="${C + 44}" text-anchor="middle" class="ring-small">${esc(c.small || "")}</text>`;
    el.innerHTML = s + `</svg>`;
  }
  window.RingChart = { render };
})();
