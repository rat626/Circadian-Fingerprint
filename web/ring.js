/* Ring chart: a 24-hour clock face (midnight at the top, clockwise).
 *
 * Kept in its own file so it can be restyled or swapped without touching the page.
 * No libraries: it writes plain SVG.
 *
 *   RingChart.render(element, {
 *     phases:  [{ name, color, from, to }],          // clock hours, 0-24 (may wrap past midnight)
 *     sleep:   { from, to } | null,                  // shaded on top of the phases
 *     events:  [{ label, start, dur, color, note }], // plans, drawn just outside the phases
 *     people:  [{ id, low, you }],                   // everyone's low point (clock hour) as dots
 *     center:  { big, small },                       // text in the middle
 *     now:     { hour, color, label } | null,       // optional clock hand for the current time
 *   });
 */
(function () {
  const S = 400, C = S / 2;                       // viewBox size and centre
  const R_PHASE = 138, W_PHASE = 30;              // phase band
  const R_EVENT = R_PHASE + W_PHASE / 2 + 9;      // plan marks, just outside the band
  const R_PEOPLE = R_PHASE - W_PHASE / 2 - 20;    // everyone's low points, just inside
  const R_TICK = R_EVENT + 18;

  const angle = h => ((h % 24) / 24) * 2 * Math.PI - Math.PI / 2;   // 0 h at the top
  const pt = (h, r) => [C + r * Math.cos(angle(h)), C + r * Math.sin(angle(h))];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  function arc(from, to, r) {                     // SVG path along the circle, clockwise
    let span = ((to - from) % 24 + 24) % 24;
    if (span === 0) span = 24;
    if (span >= 23.999) {                         // full circle: two halves
      const [x1, y1] = pt(from, r), [x2, y2] = pt(from + 12, r);
      return `M${x1} ${y1} A${r} ${r} 0 1 1 ${x2} ${y2} A${r} ${r} 0 1 1 ${x1} ${y1}`;
    }
    const [x1, y1] = pt(from, r), [x2, y2] = pt(from + span, r);
    return `M${x1} ${y1} A${r} ${r} 0 ${span > 12 ? 1 : 0} 1 ${x2} ${y2}`;
  }

  function render(el, o) {
    const parts = [];
    parts.push(`<defs><pattern id="ring-sleep" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="rgba(0,0,0,.45)"/><rect width="3" height="6" fill="rgba(0,0,0,.25)"/></pattern></defs>`);

    // track + phases
    parts.push(`<circle cx="${C}" cy="${C}" r="${R_PHASE}" fill="none" stroke="#2c2c2e" stroke-width="${W_PHASE}"/>`);
    for (const p of o.phases || [])
      parts.push(`<path d="${arc(p.from, p.to, R_PHASE)}" fill="none" stroke="${p.color}" stroke-width="${W_PHASE}"><title>${esc(p.name)}</title></path>`);
    if (o.sleep)
      parts.push(`<path d="${arc(o.sleep.from, o.sleep.to, R_PHASE)}" fill="none" stroke="url(#ring-sleep)" stroke-width="${W_PHASE}"><title>Usually asleep</title></path>`);

    // hour ticks and labels
    for (let h = 0; h < 24; h++) {
      const major = h % 6 === 0, [x1, y1] = pt(h, R_TICK - (major ? 7 : 4)), [x2, y2] = pt(h, R_TICK);
      parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${major ? "#8e8e93" : "#48484a"}" stroke-width="${major ? 2 : 1}"/>`);
    }
    for (const [h, t] of [[0, "12 AM"], [6, "6 AM"], [12, "12 PM"], [18, "6 PM"]]) {
      const [x, y] = pt(h, R_TICK + 14);
      parts.push(`<text x="${x}" y="${y}" fill="#98989f" font-size="12" font-weight="600" text-anchor="middle" dominant-baseline="middle">${t}</text>`);
    }

    // plans
    for (const e of o.events || []) {
      const end = e.start + Math.max(e.dur, 0.3);
      parts.push(`<path d="${arc(e.start, end, R_EVENT)}" fill="none" stroke="${e.color}" stroke-width="9" stroke-linecap="round"><title>${esc(e.label + (e.note ? ": " + e.note : ""))}</title></path>`);
    }

    // everyone's low points
    for (const p of o.people || []) {
      const [x, y] = pt(p.low, R_PEOPLE);
      if (p.you) {
        parts.push(`<circle cx="${x}" cy="${y}" r="9" fill="#fff"><title>You: low point</title></circle>`);
        const [lx, ly] = pt(p.low, R_PEOPLE - 22);
        parts.push(`<text x="${lx}" y="${ly}" fill="#fff" font-size="11.5" font-weight="700" text-anchor="middle" dominant-baseline="middle">You</text>`);
      } else {
        parts.push(`<circle cx="${x}" cy="${y}" r="5.5" fill="#8e8e93" stroke="#1c1c1e" stroke-width="1.5"><title>${esc(p.id)}: low point</title></circle>`);
      }
    }

    // "now" hand
    if (o.now && Number.isFinite(o.now.hour)) {
      const [x1, y1] = pt(o.now.hour, 62), [x2, y2] = pt(o.now.hour, R_PHASE + W_PHASE / 2 + 2);
      parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".9"/>`);
      parts.push(`<circle cx="${x2}" cy="${y2}" r="7" fill="${o.now.color || "#fff"}" stroke="#fff" stroke-width="2.5"><title>${esc(o.now.label || "now")}</title></circle>`);
    }

    // centre text
    if (o.center) {
      parts.push(`<text x="${C}" y="${C - 6}" fill="#f5f5f7" font-size="30" font-weight="700" text-anchor="middle">${esc(o.center.big || "")}</text>`);
      String(o.center.small || "").split("\n").forEach((line, i) =>
        parts.push(`<text x="${C}" y="${C + 18 + i * 16}" fill="#98989f" font-size="12.5" font-weight="600" text-anchor="middle">${esc(line)}</text>`));
    }

    el.innerHTML = `<svg viewBox="-34 -16 ${S + 68} ${S + 32}" role="img" aria-label="24-hour ring" style="width:100%;height:auto;display:block;font-family:inherit">${parts.join("")}</svg>`;
  }

  window.RingChart = { render };
})();
