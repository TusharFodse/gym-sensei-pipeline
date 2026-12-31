// Reel scenes on one paused GSAP timeline. window.seekReel(t) is the only clock: the timeline seeks, then the
// continuous layer (breathing, particles, rep cycles, typing) is computed from t. Nothing reads wall time.
(async function () {
  const R = window.REEL;
  const A = R.assets;
  const W = 1080, H = 1920, RED = "#e3262b";
  const $ = (id) => document.getElementById(id);
  const scenes = $("scenes"), hud = $("hud");
  function el(tag, cls, parent, html, style) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    if (style) Object.assign(e.style, style);
    (parent || scenes).appendChild(e);
    return e;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // ---- assets ---------------------------------------------------------------------------------------------
  const need = new Set(["hero", "logo"]);
  for (const b of R.beats) {
    (b.poses || []).forEach((p) => need.add(p));
    if (b.pose && b.pose !== "hero") need.add(b.pose);
    if (b.scene === "wall") { need.add("pushup_up"); need.add("pushup_down"); }
    if (b.scene === "mirror") need.add("flex");
  }
  const img = {};
  await Promise.all([...need].map(async (name) => {
    const i = new Image();
    i.src = A + (name === "hero" ? "hero.png" : "poses/" + name + ".png");
    await i.decode();
    img[name] = { src: i.src, w: i.naturalWidth, h: i.naturalHeight };
  }));
  const gen = {};
  const wanted = new Set();
  const denseOf = (names) => {
    for (const [nm, d] of Object.entries(R.sheets || {}))
      if (d.dense && d.dense.length && JSON.stringify(names) === JSON.stringify(d.frames)) return { name: nm, ...d };
    return null;
  };
  for (const b of R.beats) {
    const d = denseOf([].concat(b.actor || []));
    if (d) { b.actor = d.dense; b._dense = { loop: !!d.loop, name: d.name, keys: d.frames.length }; }
  }
  for (const b of R.beats) for (const n of [].concat(b.actor || [])) if (n !== "hero" && R.gen && R.gen[n]) wanted.add(n);
  await Promise.all([...wanted].map(async (name) => {
    const i = new Image();
    i.src = A + "gen/" + name + ".png";
    await i.decode();
    gen[name] = { src: i.src, ...R.gen[name] };
  }));
  const FLOOR = 1745, ACTOR_H = 1050;
  const REF = gen.explain || gen.point || Object.values(gen)[0] || { h: 1400, s: 1 };
  const SC = ACTOR_H / REF.h * (REF.s || 1);
  function actorGroup(parent, names, spotsFor) {
    const g = el("div", "fill", parent, null, { transformOrigin: `${W / 2}px ${FLOOR}px` });
    el("div", "abs", g, null, { left: W / 2 - 330 + "px", top: FLOOR - 34 + "px", width: "660px", height: "68px", borderRadius: "50%",
      background: "radial-gradient(ellipse at center,rgba(0,0,0,.7),rgba(227,38,43,.12) 55%,transparent 72%)" });
    const body = el("div", "fill", g, null, { transformOrigin: `${W / 2}px ${FLOOR}px`, willChange: "transform" });
    // every pose at the same body size (s = measured body scale), then one shared fit for the whole group
    const ks = names.map((n) => SC / (gen[n].s || 1));
    const lyingGroup = names.every((n) => gen[n].w > 1.3 * gen[n].h); // push-ups, plank: use almost the full screen width
    const maxW = lyingGroup ? 1076 : 1040;
    const fit = Math.min(1, ...names.map((n, i) => Math.min(maxW / (gen[n].w * ks[i]), 1250 / (gen[n].h * ks[i]))));
    const kk = ks.map((x) => x * fit);
    const rel = names.map((n, i) => -gen[n].foot * kk[i]);
    const lo = Math.min(...rel), hi = Math.max(...names.map((n, i) => rel[i] + gen[n].w * kk[i]));
    const shift = W / 2 - (lo + hi) / 2;
    const frames = names.map((n, i) => {
      const k = kk[i];
      const f = el("img", "abs", body, null, { left: rel[i] + shift + "px", top: FLOOR - gen[n].h * k + "px",
        width: gen[n].w * k + "px", height: gen[n].h * k + "px", opacity: i ? 0 : 1, transformOrigin: "50% 100%" });
      f.src = gen[n].src;
      return f;
    });
    const right = Math.max(...names.map((n, i) => rel[i] + shift + gen[n].w * kk[i]));
    const glows = spotsFor ? names.map((n, i) => {
      const sp = spotsFor[n];
      if (!sp || !sp.length) return null;
      const W0 = gen[n].w, H0 = gen[n].h;
      const gl = el("div", "abs", body, null, { left: frames[i].style.left, top: frames[i].style.top, width: frames[i].style.width,
        height: frames[i].style.height, opacity: 0,
        background: sp.map(([cx, cy, rx, ry]) => `radial-gradient(ellipse ${(rx / W0) * 100}% ${(ry / H0) * 100}% at ${(cx / W0) * 100}% ${(cy / H0) * 100}%,rgba(255,112,24,.82),rgba(240,60,20,.55) 50%,rgba(227,38,43,0) 82%)`).join(",") });
      gl.style.webkitMaskImage = gl.style.maskImage = `url("${gen[n].src}")`;
      gl.style.webkitMaskSize = gl.style.maskSize = "100% 100%";
      return gl;
    }) : [];
    // frames are positioned so their anchor (feet, or hands for wall push-ups) lands exactly at x = shift
    return { g, body, frames, right, glows, anchorX: shift };
  }
  const actors = [];
  const world = el("div", "fill", $("cam"), null, { willChange: "transform", transformOrigin: "50% 60%" });
  world.appendChild($("heroMode"));
  const actorLayer = el("div", "fill", world);
  world.appendChild(scenes);
  $("heroImg").src = img.hero.src;
  $("headImg").src = img.hero.src;
  const mask = `url("${img.hero.src}")`;
  for (const id of ["glow", "eyes"]) {
    const s = $(id).style;
    s.webkitMaskImage = s.maskImage = mask;
    s.webkitMaskSize = s.maskSize = "100% 100%";
  }
  $("eyes").style.background =
    "radial-gradient(circle 34px at 43.5% 21.6%,rgba(255,255,255,1),rgba(255,80,80,.6) 45%,transparent 75%)," +
    "radial-gradient(circle 34px at 55.5% 21.6%,rgba(255,255,255,1),rgba(255,80,80,.6) 45%,transparent 75%)";
  const GLOW = {
    chest: "radial-gradient(ellipse 34% 13% at 50% 44%,rgba(255,90,40,.95),rgba(227,38,43,.5) 50%,transparent 75%)",
    abs: "radial-gradient(ellipse 15% 17% at 50% 65%,rgba(255,110,40,.95),rgba(227,38,43,.5) 50%,transparent 76%)",
    arms: "radial-gradient(ellipse 12% 17% at 17% 55%,rgba(255,90,40,.9),transparent 75%)," +
      "radial-gradient(ellipse 12% 17% at 83% 55%,rgba(255,90,40,.9),transparent 75%)",
  };
  const glowFor = (area) => (area === "all" ? [GLOW.chest, GLOW.abs, GLOW.arms].join(",") : GLOW[area] || "none");

  // ---- background ----------------------------------------------------------------------------------------
  const bg = $("bg");
  bg.style.background = "radial-gradient(ellipse 90% 60% at 50% 38%,#24272e 0%,#121418 55%,#07080a 100%)";
  let plate = null, track = null, tileW = 0;
  if (R.bg) {
    plate = el("img", "abs", bg, null, { left: "-60px", top: "-90px", width: "1200px", height: "2100px", objectFit: "cover",
      willChange: "transform", opacity: ".95" });
    plate.src = A + R.bg;
    await plate.decode();
    if (R.bg_tile) {
      const tileImg = new Image();
      tileImg.src = A + R.bg_tile;
      await tileImg.decode();
      tileW = (tileImg.naturalWidth / Math.max(1, tileImg.naturalHeight)) * 2100;
      const copies = Math.max(2, Math.ceil(2400 / Math.max(1, tileW)) + 1);
      track = el("div", "abs", bg, null, { left: "-60px", top: "-90px", width: Math.ceil(tileW * copies) + "px",
        height: "2100px", opacity: 0, display: "flex", willChange: "transform" });
      for (let i = 0; i < copies; i++) {
        const seg = el("img", null, track, null, { width: tileW + "px", height: "2100px", flexShrink: "0", display: "block" });
        seg.src = tileImg.src;
      }
      bg.insertBefore(track, plate.nextSibling);
    }
    el("div", "fill", bg, null, { background: "linear-gradient(180deg,rgba(7,8,10,.82) 0%,rgba(7,8,10,.35) 38%,rgba(7,8,10,.15) 70%,rgba(7,8,10,.55) 100%)" });
  }
  const rays = el("div", "abs", bg, null, {
    left: "-540px", top: "-900px", width: "2160px", height: "2160px", opacity: R.bg ? ".1" : ".22",
    background: "repeating-conic-gradient(from 0deg at 50% 50%,rgba(227,38,43,.0) 0deg 9deg,rgba(227,38,43,.55) 11deg 13deg,rgba(227,38,43,0) 15deg 24deg)",
    webkitMaskImage: "radial-gradient(circle at 50% 50%,#000 10%,transparent 62%)", willChange: "transform",
  });
  el("div", "abs", bg, null, { left: "190px", top: "-200px", width: "700px", height: "1500px", opacity: ".22",
    background: "radial-gradient(ellipse 50% 100% at 50% 0%,rgba(255,255,255,.5),rgba(255,255,255,.12) 45%,transparent 75%)",
    clipPath: "polygon(38% 0,62% 0,100% 100%,0 100%)" });
  el("div", "abs", bg, null, { left: 0, right: 0, bottom: 0, height: "420px",
    background: "linear-gradient(0deg,rgba(227,38,43,.28),transparent)" });
  const dust = [];
  for (let i = 0; i < 46; i++) {
    const s = 3 + ((i * 37) % 7);
    dust.push({ e: el("div", "abs", bg, null, { width: s + "px", height: s + "px", borderRadius: "50%",
      background: i % 5 ? "rgba(255,255,255,.55)" : "rgba(255,70,70,.8)" }), x: (i * 211) % W, sp: 20 + ((i * 53) % 60),
      ph: (i * 0.73) % 6.28, y0: (i * 389) % H });
  }

  // ---- HUD ------------------------------------------------------------------------------------------------
  el("div", "abs", hud, `<span class="emoji">🏋️</span> ${esc(R.handle || "")}`, { left: "44px", top: "64px",
    fontSize: "38px", fontFamily: "Impact", opacity: ".85", letterSpacing: "2px" });
  const dayChip = el("div", "abs chip", hud, esc(R.chip || ""), { right: "44px", top: "52px", opacity: 0 });

  // ---- timeline -------------------------------------------------------------------------------------------
  const tl = gsap.timeline({ paused: true, defaults: { ease: "power3.out" } });
  const BIG = new Set(["punch", "day", "words", "outro", "cross", "logo"]);
  const flash = el("div", "fill", hud, null, { background: "#fff", opacity: 0, mixBlendMode: "overlay" });
  // kinetic type: words rise in one after another instead of a slide-style block pop
  function popWords(e, at, stagger = 0.07) {
    if (e.children.length) return pop(e, at);
    const words = e.textContent.split(/\s+/).filter(Boolean);
    e.innerHTML = words.map((w) => `<span style="display:inline-block;white-space:pre">${esc(w)} </span>`).join("");
    tl.set(e, { autoAlpha: 1 }, at);
    gsap.set(e, { autoAlpha: 0 });
    return tl.fromTo(e.children, { autoAlpha: 0, y: 70, rotation: 7, scale: 1.25 },
      { autoAlpha: 1, y: 0, rotation: 0, scale: 1, duration: 0.34, ease: "back.out(2.2)", stagger }, at);
  }
  const beats = R.beats;
  const MODE = { normal: { autoAlpha: 1, y: 0, scale: 1 }, dim: { autoAlpha: 0.22, y: 150, scale: 0.94 },
    low: { autoAlpha: 0.55, y: 90, scale: 0.97 }, hide: { autoAlpha: 0, y: 80, scale: 0.96 } };
  const HERO = { exercise: "dim", wall: "dim", mirror: "dim", delivery: "dim", punch: "normal" };
  const pop = (e, at, from = 1.7) => tl.fromTo(e, { autoAlpha: 0, scale: from }, { autoAlpha: 1, scale: 1, duration: 0.34, ease: "back.out(2.2)" }, at);
  const slideIn = (e, at, dx = -90) => tl.fromTo(e, { autoAlpha: 0, x: dx }, { autoAlpha: 1, x: 0, duration: 0.3 }, at);
  const shake = (e, at, amt = 16) => tl.fromTo(e, { x: -amt }, { x: 0, duration: 0.42, ease: "elastic.out(1.2,0.25)" }, at);
  const punchCam = (at, s = 1.07) => tl.fromTo("#cam", { scale: s }, { scale: 1, duration: 0.5, ease: "power3.out", immediateRender: false }, at);
  const stepper = [];
  const typing = [];
  const cycles = [];

  function ring(parent, x, y, size, color) {
    const r = size / 2 - 12, c = 2 * Math.PI * r;
    const w = el("div", "abs", parent, `<svg width="${size}" height="${size}"><circle cx="${size / 2}" cy="${size / 2}" r="${r}" stroke="rgba(255,255,255,.15)" stroke-width="18" fill="none"/><circle class="arc" cx="${size / 2}" cy="${size / 2}" r="${r}" stroke="${color}" stroke-width="18" fill="none" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c}" transform="rotate(-90 ${size / 2} ${size / 2})"/></svg>`, { left: x + "px", top: y + "px" });
    return { w, arc: w.querySelector(".arc"), c };
  }
  function poseCard(parent, names, maxW, maxH, top) {
    const im = img[names[0]];
    const k = Math.min(maxW / im.w, maxH / im.h);
    const w = Math.round(im.w * k), h = Math.round(im.h * k);
    const card = el("div", "abs card", parent, null, { left: (W - w) / 2 + "px", top: top + "px", width: w + "px", height: h + "px" });
    const frames = names.map((n, i) => el("img", null, card, null, { position: "absolute", inset: 0, opacity: i ? 0 : 1 }));
    frames.forEach((f, i) => (f.src = img[names[i]].src));
    return { card, frames, w, h };
  }
  const icons = {
    dumbbell: `<svg viewBox="0 0 200 120" width="250"><rect x="10" y="30" width="26" height="60" rx="6" fill="#fff"/><rect x="38" y="18" width="26" height="84" rx="6" fill="#fff"/><rect x="64" y="52" width="72" height="16" rx="6" fill="#bbb"/><rect x="136" y="18" width="26" height="84" rx="6" fill="#fff"/><rect x="164" y="30" width="26" height="60" rx="6" fill="#fff"/></svg>`,
    bill: `<svg viewBox="0 0 160 200" width="170"><path d="M10 8h140v184l-18-12-17 12-17-12-17 12-17-12-17 12-17-12-17 12z" fill="#f4f1ea"/><rect x="30" y="34" width="100" height="12" rx="4" fill="#c9c3b6"/><rect x="30" y="60" width="70" height="10" rx="4" fill="#c9c3b6"/><rect x="30" y="80" width="86" height="10" rx="4" fill="#c9c3b6"/><text x="80" y="160" text-anchor="middle" font-family="Impact" font-size="44" fill="#e3262b">₹₹₹₹</text><path d="M55 104h50M80 92v24" stroke="#e3262b" stroke-width="10" stroke-linecap="round"/></svg>`,
  };

  for (let bi = 0; bi < beats.length; bi++) {
    const b = beats[bi], next = beats[bi + 1];
    const c = el("div", "fill", scenes);
    const s0 = b.start, cue = b.cue_t, end = b.end;
    gsap.set(c, { autoAlpha: 0 });
    tl.set(c, { autoAlpha: 1 }, s0);
    const carry = next && b.scene === "checklist" && next.scene === "checklist_fail";
    const names = [].concat(b.actor || []);
    const acting = names.length > 0 && names.every((n) => gen[n]);
    let actor = null;
    if (acting) {
      actor = actorGroup(actorLayer, names, b.glow_spots);
      actors.push({ b, ...actor, rep: names.length > 1 });
      gsap.set(actor.g, { autoAlpha: 0 });
      const prev = beats[bi - 1];
      const same = prev && JSON.stringify([].concat(prev.actor || [])) === JSON.stringify(names);
      if (same) tl.set(actor.g, { autoAlpha: 1 }, s0);
      else {
        tl.set(actor.g, { autoAlpha: 1 }, s0); // clean cut to the new pose: full opacity, no pop, no bounce
      }
      if (next) tl.set(actor.g, { autoAlpha: 0 }, end);
      if (b._dense) {
        const dur = end - s0;
        const tempo = { squat: 2.2, pushup: 2.2, wall: 2.0, jack: 1.5, walk: 1.15, jack7: 2.4, walk8: 1.1 }[b._dense.name] || 2.0;
        const sh = (R.sheets || {})[b._dense.name] || {};
        const k = parseFloat(actor.frames[0].style.width) / gen[names[0]].w; // frame px -> screen px
        // a foot-locked walk shows exactly one walk frame per video frame: no repeats, no skips, no stutter
        const evenWalk = b._dense.loop && sh.travel_cycle;
        cycles.push({ b, frames: actor.frames, dense: true, loop: b._dense.loop, keys: b._dense.keys,
          travel: sh.travel_cycle ? sh.travel_cycle * k : 0,
          period: evenWalk ? actor.frames.length / (R.fps || 30) : b._dense.loop ? tempo : Math.min(tempo, Math.max(1.2, dur * 0.95)) });
      } else if (names.length > 1) cycles.push({ b, frames: actor.frames, bob: false, seq: names.length > 2, loop: !!gen[names[0]].loop,
        period: b.label === "WALKING" ? (names.length > 2 ? 0.9 : 0.62) : names.length > 2 ? 1.25 : 1.1 });
    }
    if (next && !carry) tl.to(c, { autoAlpha: 0, duration: 0.12, ease: "none" }, end - 0.12);
    else if (next) tl.set(c, { autoAlpha: 0 }, end);
    // hero mode + bounce
    const mode = acting ? "hide" : b.scene === "punch" && b.pose && b.pose !== "hero" ? "low" : HERO[b.scene] || "normal";
    tl.to("#heroMode", { ...MODE[mode], duration: 0.38 }, s0);
    // (no bounce on the hero: the character stays steady)
    const prevActor = bi ? JSON.stringify([].concat(beats[bi - 1].actor || [])) : "";
    const sameShot = bi && prevActor === JSON.stringify(names) && !BIG.has(b.scene);
    if (bi && BIG.has(b.scene)) tl.fromTo(flash, { opacity: 0.32 }, { opacity: 0, duration: 0.3, ease: "power2.out", immediateRender: false }, s0);
    if (bi && sameShot) punchCam(s0, 1.02);
    if (bi && !sameShot) {
      punchCam(s0, 1.032);
      // crisp micro-punch cut (no heavy blur mush that reads as lag)
      tl.fromTo("#cam", { filter: "brightness(1.12)" }, { filter: "brightness(1)", duration: 0.16, ease: "power2.out", immediateRender: false }, s0);
      tl.set("#cam", { filter: "none" }, s0 + 0.17);
    }

    switch (b.scene) {
      case "checklist":
      case "checklist_fail": {
        if (b.title) el("div", "abs big center", c, esc(b.title), { top: "150px", fontSize: "70px", color: "#bbb" });
        b.items.forEach((it, n) => {
          const row = el("div", "abs row", c, null, { left: "110px", top: 250 + n * 140 + "px" });
          const box = el("div", "box", row);
          const mark = el("div", "emoji", box, it.ok ? "✔" : "✖", { color: it.ok ? "#3ddc84" : "#ff3b3f", fontFamily: "Segoe UI Symbol" });
          const txt = el("div", "big", row, esc(it.text), { fontSize: "104px", color: it.ok ? "#fff" : "#ff3b3f" });
          const carried = !it.cue && b.scene === "checklist_fail";
          if (carried) return;
          slideIn(row, it.t - 0.05);
          pop(mark, it.t + 0.22, 2.4);
          if (!it.ok) {
            shake(row, it.t + 0.25, 26);
            const q = el("div", "abs big red", c, "?", { left: "880px", top: 250 + n * 140 - 40 + "px", fontSize: "200px" });
            pop(q, it.t + 0.35, 2.5);
            tl.to(q, { rotation: 12, yoyo: true, repeat: 3, duration: 0.18, ease: "sine.inOut" }, it.t + 0.6);
            tl.to("#heroBounce", { x: 14, yoyo: true, repeat: 5, duration: 0.06, ease: "none" }, it.t + 0.25);
          }
        });
        break;
      }
      case "punch": {
        const size = b.text.length > 20 ? 96 : b.text.length > 14 ? 112 : 150;
        const t = el("div", "abs big center", c, esc(b.text), { top: "190px", fontSize: size + "px", padding: "0 50px" });
        popWords(t, s0 + 0.04);
        if (b.emoji) {
          const e = el("div", "abs emoji", c, b.emoji, { right: "70px", top: size > 120 ? "440px" : "470px", fontSize: "170px" });
          pop(e, s0 + 0.25, 0.2);
          tl.to(e, { rotation: 14, yoyo: true, repeat: 5, duration: 0.2, ease: "sine.inOut" }, s0 + 0.6);
        }
        if (!acting && b.pose && b.pose !== "hero" && img[b.pose]) {
          const p = poseCard(c, [b.pose], 640, 560, 520);
          p.card.style.border = "6px solid " + RED;
          tl.fromTo(p.card, { autoAlpha: 0, y: 120, rotation: -4 }, { autoAlpha: 1, y: 0, rotation: 0, duration: 0.4, ease: "back.out(1.6)" }, s0 + 0.12);
        }
        break;
      }
      case "logo": {
        const t = el("div", "abs big center", c, "MAIN HOON TUMHARA", { top: "190px", fontSize: "72px", color: "#ddd" });
        slideIn(t, s0, 0);
        const lg = el("img", "abs", c, null, { left: "190px", top: "300px", width: "700px", filter: "drop-shadow(0 0 30px rgba(227,38,43,.7)) drop-shadow(0 10px 0 #000)" });
        lg.src = img.logo.src;
        pop(lg, s0 + 0.25, 0.4);
        tl.fromTo("#eyes", { opacity: 0 }, { opacity: 1, duration: 0.15, yoyo: true, repeat: 1, immediateRender: false }, s0 + 0.35);
        break;
      }
      case "day": {
        const top = el("div", "abs big center", c, esc(b.header || "WELCOME TO"), { top: "150px", fontSize: "64px", color: "#ccc" });
        slideIn(top, s0, 0);
        const d = el("div", "abs big center", c, `DAY <span class="red" style="font-size:330px">${b.day}</span><span style="font-size:110px;color:#bbb"> / ${b.total}</span>`, { top: "220px", fontSize: "140px" });
        pop(d, cue, 2.2);
        const sub = el("div", "abs big center", c, esc(b.sub || "FITNESS CHALLENGE"), { top: "570px", fontSize: "82px" });
        slideIn(sub, cue + 0.35, 0);
        const bar = el("div", "abs", c, null, { left: "90px", top: "690px", width: "900px", height: "34px", display: "flex", gap: "6px" });
        for (let i = 0; i < b.total; i++) {
          const seg = el("div", null, bar, null, { flex: 1, borderRadius: "6px", background: i < b.day ? RED : "rgba(255,255,255,.18)",
            boxShadow: i < b.day ? "0 0 20px " + RED : "none" });
          tl.fromTo(seg, { scaleY: 0 }, { scaleY: 1, duration: 0.2 }, cue + 0.45 + i * 0.025);
        }
        if (R.chip) tl.to(dayChip, { opacity: 1, duration: 0.3 }, end - 0.2);
        break;
      }
      case "cross": {
        const t = el("div", "abs big center", c, esc(b.text), { top: "170px", fontSize: "330px" });
        pop(t, cue - 0.05, 1.9);
        const line = el("div", "abs", c, null, { left: "180px", top: "330px", width: "720px", height: "40px", background: RED,
          borderRadius: "20px", boxShadow: "0 0 40px " + RED, transformOrigin: "0 50%", rotate: "-9deg" });
        tl.fromTo(line, { scaleX: 0 }, { scaleX: 1, duration: 0.25, ease: "power2.in" }, cue + 0.45);
        shake(t, cue + 0.7, 22);
        const sub = el("div", "abs big center", c, esc(b.sub) + ' <span class="emoji">🏠</span>', { top: "560px", fontSize: "80px" });
        slideIn(sub, cue + 0.75, 0);
        break;
      }
      case "versus": {
        for (const [side, x] of [["left", 60], ["right", 560]]) {
          const it = b[side];
          const card = el("div", "abs", c, `<div style="height:280px;display:flex;align-items:center;justify-content:center">${icons[it.icon] || `<span class="emoji" style="font-size:190px">${esc(it.emoji || (it.ok ? "✅" : "❌"))}</span>`}</div><div class="big" style="font-size:64px;text-align:center">${esc(it.text)}</div>`,
            { left: x + "px", top: "200px", width: "460px", height: "420px", borderRadius: "30px", paddingTop: "20px", boxSizing: "border-box",
              background: "rgba(20,22,27,.88)", border: "5px solid " + (it.ok ? "#3ddc84" : "#ff3b3f"), boxShadow: "0 25px 60px rgba(0,0,0,.6)" });
          const badge = el("div", "abs emoji", c, it.ok ? "✔" : "✖", { left: x + 370 + "px", top: "160px", width: "110px", height: "110px",
            borderRadius: "50%", background: it.ok ? "#3ddc84" : "#ff3b3f", color: "#fff", fontSize: "70px", display: "flex",
            alignItems: "center", justifyContent: "center", fontFamily: "Segoe UI Symbol", boxShadow: "0 6px 0 #000" });
          tl.fromTo(card, { autoAlpha: 0, y: 100 }, { autoAlpha: 1, y: 0, duration: 0.35, ease: "back.out(1.5)" }, it.t - 0.05);
          pop(badge, it.t + 0.3, 2.6);
          if (!it.ok) shake(card, it.t + 0.35, 24);
        }
        break;
      }
      case "swap": {
        const a = el("div", "abs big center", c, esc(b.from), { top: "230px", fontSize: "128px", color: "#ccc" });
        pop(a, s0 + 0.02, 1.4);
        const line = el("div", "abs", c, null, { left: "80px", top: "282px", width: "920px", height: "26px", background: RED, borderRadius: "13px", transformOrigin: "0 50%" });
        tl.fromTo(line, { scaleX: 0 }, { scaleX: 1, duration: 0.25 }, s0 + 0.55);
        tl.to([a, line], { y: 260, rotation: 10, autoAlpha: 0, duration: 0.45, ease: "power2.in" }, cue - 0.35);
        const bb = el("div", "abs big center", c, esc(b.to) + ' <span class="green" style="font-family:Segoe UI Symbol">✔</span>', { top: "300px", fontSize: "150px" });
        pop(bb, cue, 2);
        break;
      }
      case "exercise": {
        // step tracker carried across all exercise beats
        const track = el("div", "abs", c, null, { left: "140px", top: "150px", width: "800px", height: "90px" });
        el("div", "abs", track, null, { left: "40px", right: "40px", top: "41px", height: "8px", background: "rgba(255,255,255,.18)", borderRadius: "4px" });
        el("div", "abs", track, null, { left: "40px", width: ((b.step - 1) / ((b.steps || 5) - 1 || 1)) * 720 + "px", top: "41px", height: "8px", background: RED, borderRadius: "4px" });
        const steps = b.steps || 5;
        for (let i = 1; i <= steps; i++) {
          const done = i < b.step, cur = i === b.step;
          const n = el("div", "abs big", track, done ? "✔" : String(i), { left: (i - 1) * (720 / Math.max(1, steps - 1)) + "px", top: 0, width: "88px", height: "88px",
            borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "52px", WebkitTextStroke: "0",
            background: done ? "#3ddc84" : cur ? RED : "#2a2d33", boxShadow: cur ? "0 0 30px " + RED : "0 5px 0 #000", fontFamily: done ? "Segoe UI Symbol" : "Impact" });
          if (cur) pop(n, s0 + 0.05, 1.8);
        }
        let top = 255;
        if (!acting) {
          const tall = img[b.poses[0]].h > img[b.poses[0]].w;
          const p = poseCard(c, b.poses, 900, tall ? 640 : 520, 290);
          tl.fromTo(p.card, { autoAlpha: 0, scale: 0.86, y: 40 }, { autoAlpha: 1, scale: 1, y: 0, duration: 0.32, ease: "back.out(1.4)" }, s0);
          cycles.push({ b, frames: p.frames, card: p.card, bob: b.label === "WALKING" });
          top = 300 + p.h + 40;
        }
        if (b.timer) {
          const rg = ring(c, 390, top - 10, 300, RED);
          tl.fromTo(rg.arc, { attr: { "stroke-dashoffset": rg.c } }, { attr: { "stroke-dashoffset": 0 }, duration: end - s0, ease: "none" }, s0);
          const num = el("div", "abs big center", c, `${b.value}<span style="font-size:60px">s</span>`, { top: top + 70 + "px", fontSize: "150px" });
          pop(num, s0 + 0.1);
        } else {
          const num = el("div", "abs big center", c, `${b.value}<span class="red" style="font-size:96px"> ${esc(b.unit)}</span>`, { top: top + "px", fontSize: acting ? "210px" : "250px" });
          pop(num, s0 + 0.1, 2.1);
        }
        const lab = el("div", "abs big center", c, esc(b.label), { top: top + (acting ? 225 : 300) + "px", fontSize: acting ? "104px" : "120px" });
        popWords(lab, s0 + 0.2);
        if (b.muscle) {
          const mc = el("div", "abs chip", c, "🔥 " + esc(b.muscle), { left: 0, right: 0, margin: "0 auto", width: "fit-content",
            top: top + (acting ? 345 : 430) + "px", fontSize: "40px", background: "linear-gradient(90deg,#ff7a1a,#e3262b)" });
          pop(mc, s0 + 0.45, 1.6);
        }
        break;
      }
      case "wall": {
        const t = el("div", "abs big center", c, esc(b.text), { top: "150px", fontSize: "130px" });
        popWords(t, cue);
        if (!acting) {
        el("div", "abs", c, null, { left: "760px", top: "330px", width: "260px", height: "980px", borderRadius: "10px",
          background: "repeating-linear-gradient(0deg,#7a2f22 0 58px,#2a1410 58px 66px)," +
            "repeating-linear-gradient(90deg,transparent 0 120px,#2a1410 120px 128px)", boxShadow: "inset 20px 0 40px rgba(0,0,0,.6)" });
        el("div", "abs", c, null, { left: "60px", right: "60px", top: "1300px", height: "12px", background: "#2a2d33", borderRadius: "6px" });
        const holder = el("div", "abs card", c, null, { left: "120px", top: "700px", width: "660px", height: "384px",
          transformOrigin: "100% 50%", rotate: "-34deg", border: "6px solid #e3262b" });
        const frames = ["pushup_up", "pushup_down"].map((n, i) => {
          const f = el("img", null, holder, null, { position: "absolute", inset: 0, opacity: i ? 0 : 1 });
          f.src = img[n].src;
          return f;
        });
        tl.fromTo(holder, { autoAlpha: 0, x: -160 }, { autoAlpha: 1, x: 0, duration: 0.38, ease: "back.out(1.3)" }, s0);
        cycles.push({ b, frames, card: holder });
        }
        if (acting && gen[names[0]].sheet === "wall") {
          const handsAt = R.sheets && R.sheets.wall && R.sheets.wall.by_hands ? actor.anchorX : actor.right - 14;
          const wall = el("div", "abs", actorLayer, null, { left: handsAt - 2 + "px", top: "520px", width: "230px", height: FLOOR - 520 + 6 + "px",
            background: "linear-gradient(90deg,#9aa0a8,#6d737b 40%,#4a4f56)", borderRadius: "6px", boxShadow: "-18px 0 40px rgba(0,0,0,.55)" });
          actorLayer.insertBefore(wall, actor.g);
          gsap.set(wall, { autoAlpha: 0 });
          tl.set(wall, { autoAlpha: 1 }, s0);
          if (next) tl.set(wall, { autoAlpha: 0 }, end);
        }
        const ok = el("div", "abs chip", c, "EASY START ✔", { left: "330px", top: acting ? "320px" : "1330px", background: "#3ddc84", color: "#08120c" });
        pop(ok, cue + 0.5);
        break;
      }
      case "mirror": {
        const m = el("div", "abs", c, null, { left: acting ? "150px" : "250px", top: acting ? "470px" : "250px", width: acting ? "780px" : "580px", height: acting ? "1300px" : "760px", borderRadius: acting ? "390px 390px 30px 30px" : "290px 290px 30px 30px",
          border: "16px solid #c9ced6", boxShadow: "0 0 0 6px #555b64,0 30px 80px rgba(0,0,0,.7),inset 0 0 60px rgba(0,0,0,.8)", overflow: "hidden",
          background: "linear-gradient(160deg,#2b3440,#0d1116)" });
        if (acting) { actorLayer.insertBefore(m, actor.g); tl.set(m, { autoAlpha: 0 }, end); }
        else el("img", null, m, null, { position: "absolute", left: "-10%", top: "18%", width: "120%" }).src = img.flex.src;
        const shine = el("div", "abs", m, null, { left: "-60%", top: 0, width: "40%", height: "100%", transform: "skewX(-18deg)",
          background: "linear-gradient(90deg,transparent,rgba(255,255,255,.35),transparent)" });
        tl.fromTo(m, { autoAlpha: 0, scale: 0.8 }, { autoAlpha: 1, scale: 1, duration: 0.4, ease: "back.out(1.5)" }, s0);
        tl.fromTo(shine, { left: "-60%" }, { left: "130%", duration: 0.9, ease: "power1.inOut" }, s0 + 0.5);
        const st = el("div", "abs big stamp", c, esc(b.text) + " 😏", { left: "190px", top: acting ? "250px" : "1060px", rotate: "-8deg" });
        pop(st, cue, 2.4);
        shake(st, cue + 0.3, 14);
        for (let i = 0; i < 5; i++) {
          const sp = el("div", "abs emoji", c, "✨", { left: [180, 840, 210, 860, 520][i] + "px", top: [300, 380, 820, 760, 200][i] + "px", fontSize: "70px" });
          pop(sp, s0 + 0.6 + i * 0.18, 0.1);
        }
        break;
      }
      case "delivery": {
        const t = el("div", "abs big center", c, esc(b.header || "NO SHORTCUT"), { top: "150px", fontSize: "110px" });
        slideIn(t, s0, 0);
        const box = el("div", "abs", c, `<div class="big" style="position:absolute;left:0;right:0;top:${acting ? 100 : 170}px;text-align:center;font-size:120px;color:#3b2412;-webkit-text-stroke:0;text-shadow:none">${esc(b.text)} <span class="emoji">💪</span></div>`,
          { left: "220px", top: acting ? "270px" : "360px", width: "640px", height: acting ? "330px" : "460px", borderRadius: "14px", background: "linear-gradient(180deg,#c38b52,#a2703f)",
            boxShadow: "0 30px 60px rgba(0,0,0,.6),inset 0 -20px 40px rgba(0,0,0,.25)" });
        el("div", "abs", box, null, { left: "270px", top: 0, width: "100px", height: "100%", background: "rgba(230,200,150,.55)" });
        tl.fromTo(box, { autoAlpha: 0, y: -700, rotation: -8 }, { autoAlpha: 1, y: 0, rotation: 0, duration: 0.6, ease: "bounce.out" }, s0);
        const st = el("div", "abs big stamp", c, esc(b.sub), { left: "120px", top: acting ? "520px" : "880px", fontSize: "70px", rotate: "-6deg" });
        pop(st, cue, 2.4);
        shake(box, cue + 0.2, 18);
        break;
      }
      case "words": {
        b.words.forEach((w, n) => {
          const e = el("div", "abs big center" + (n === 2 ? " red" : ""), c, esc(w.text), { top: 170 + n * 205 + "px", fontSize: n === 2 ? "190px" : "170px" });
          pop(e, w.t, 2.3);
          punchCam(w.t, 1.01);
          tl.fromTo("#aura", { opacity: 0.2 + n * 0.25 }, { opacity: 0.35 + n * 0.25, duration: 0.6, immediateRender: false }, w.t);
          tl.fromTo("#eyes", { opacity: 1 }, { opacity: n === 2 ? 0.9 : 0.2, duration: 0.5, immediateRender: false }, w.t);
          const bolt = el("div", "abs", c, `<svg viewBox="0 0 100 300" width="120"><path d="M60 0L10 160h40L30 300 90 120H50z" fill="#fff" stroke="${RED}" stroke-width="6"/></svg>`,
            { left: n % 2 ? "880px" : "60px", top: 900 + n * 60 + "px", filter: "drop-shadow(0 0 20px #ff3b3f)" });
          tl.fromTo(bolt, { autoAlpha: 1, scale: 1.3 }, { autoAlpha: 0, scale: 1, duration: 0.35, ease: "power1.in" }, w.t);
        });
        tl.to("#aura", { opacity: 0, duration: 0.3 }, end - 0.2);
        tl.to("#eyes", { opacity: 0, duration: 0.3 }, end - 0.2);
        break;
      }
      case "comment": {
        const hd = el("div", "abs big center", c, esc(b.header || "COMMENT KARO") + ' <span class="emoji">👇</span>', { top: "160px", fontSize: "110px" });
        pop(hd, cue - 0.1, 1.6);
        const card = el("div", "abs", c, null, { left: "80px", top: "360px", width: "920px", height: "260px", borderRadius: "34px",
          background: "#f5f6f8", boxShadow: "0 30px 60px rgba(0,0,0,.6)" });
        const av = el("img", "abs", card, null, { left: "34px", top: "40px", width: "120px", height: "120px", borderRadius: "50%", objectFit: "cover", background: "#111" });
        av.src = img.logo.src;
        el("div", "abs", card, "champion_01", { left: "180px", top: "44px", fontSize: "40px", color: "#555", fontFamily: "Segoe UI,Arial", fontWeight: 700 });
        const msg = el("div", "abs", card, "", { left: "180px", top: "104px", fontSize: "70px", color: "#111", fontFamily: "Segoe UI,Arial,Segoe UI Emoji", fontWeight: 800 });
        const heart = el("div", "abs emoji", card, "❤️", { right: "40px", top: "86px", fontSize: "80px" });
        tl.fromTo(card, { autoAlpha: 0, y: 80 }, { autoAlpha: 1, y: 0, duration: 0.35, ease: "back.out(1.4)" }, s0 + 0.1);
        typing.push({ e: msg, text: b.text, t0: cue + 0.25, t1: b.speech_end - 0.35 });
        pop(heart, b.speech_end - 0.2, 2.6);
        break;
      }
      case "outro": {
        const t = el("div", "abs big center", c, esc(b.text || "MILTE HAIN KAL,"), { top: "170px", fontSize: "130px" });
        popWords(t, s0 + 0.05);
        const t2 = el("div", "abs big center red", c, esc(b.sub || "CHAMPIONS!"), { top: "310px", fontSize: "170px" });
        pop(t2, s0 + 0.45, 2.1);
        if (b.chip) {
          const chip = el("div", "abs chip", c, esc(b.chip), { left: 0, right: 0, margin: "0 auto", width: "fit-content", top: "540px", fontSize: "54px" });
          pop(chip, s0 + 0.9);
        }
        if (!acting) {
          const lg = el("img", "abs", c, null, { left: "380px", top: "640px", width: "320px", filter: "drop-shadow(0 0 20px rgba(227,38,43,.6))" });
          lg.src = img.logo.src;
          pop(lg, s0 + 1.1, 0.4);
        }
        tl.to("#glow", { opacity: 1, duration: 0.4 }, s0 + 0.3);
        tl.to("#eyes", { opacity: 0.9, duration: 0.3 }, s0 + 0.3);
        break;
      }
    }
  }

  // ---- captions: 1-3 words at a time, the spoken word highlighted --------------------------------------------
  const chunks = [];
  if (R.captions !== false) {
    for (const b of beats) {
      const sp = b.spoken || [];
      if (!sp.length) continue;
      const shown = (b.roman || "").split(/\s+/).filter(Boolean);
      const words = shown.length ? shown : sp.map((w) => w.text);
      const t0 = sp[0].start, t1 = sp[sp.length - 1].end;
      const total = words.reduce((n, w) => n + w.length + 1, 0);
      let acc = 0;
      const timed = words.map((w, i) => {
        if (!shown.length || shown.length === sp.length) return { w, s: sp[Math.min(i, sp.length - 1)].start };
        const s = t0 + (t1 - t0) * (acc / total);
        acc += w.length + 1;
        return { w, s };
      });
      let cur = [];
      timed.forEach((x, i) => {
        cur.push(x);
        if (cur.length === 3 || /[,.!?।]$/.test(x.w) || i === timed.length - 1) { chunks.push({ words: cur, start: cur[0].s, beat: b }); cur = []; }
      });
    }
    chunks.forEach((c, i) => (c.end = i + 1 < chunks.length ? Math.min(chunks[i + 1].start, c.beat.speech_end + 0.25) : c.beat.speech_end + 0.25));
  }
  const cap = el("div", "abs big center", hud, "", { top: "1395px", fontSize: "86px", padding: "0 60px", lineHeight: "1.05",
    fontFamily: "Impact,'Nirmala UI','Noto Sans Devanagari',sans-serif" });
  let capKey = "";
  function captions(t) {
    const c = chunks.find((x) => t >= x.start && t < x.end);
    // lying poses (push-up, plank) sit low on the floor: lift the captions above them
    const lowPose = c && [].concat(c.beat.actor || []).every((n) => gen[n] && gen[n].w > gen[n].h);
    const capTop = lowPose ? "1150px" : "1395px";
    if (cap.style.top !== capTop) cap.style.top = capTop;
    if (!c) { if (capKey) { cap.innerHTML = ""; capKey = ""; } return; }
    let k = 0;
    c.words.forEach((x, i) => { if (t >= x.s) k = i; });
    const key = c.start + ":" + k;
    if (key !== capKey) {
      cap.innerHTML = c.words.map((x, i) => `<span style="display:inline-block;margin:0 14px;transform-origin:50% 70%;color:${i === k ? "#ff3b3f" : "#fff"}">${esc(x.w.replace(/[।]/g, ""))}</span>`).join("");
      capKey = key;
    }
    const age = t - c.words[k].s;
    const sp = cap.children[k];
    if (sp) sp.style.transform = `scale(${1 + 0.12 * Math.exp(-age * 14)})`;
    cap.style.transform = `translateY(${18 * Math.exp(-(t - c.start) * 16)}px)`;
  }

  // ---- continuous layer -----------------------------------------------------------------------------------
  const heroBreath = $("heroBreath"), glow = $("glow"), head = $("head");
  const smooth = (x) => x * x * (3 - 2 * x);
  let lastGlow = "";
  function beatAt(t) {
    for (let i = beats.length - 1; i >= 0; i--) if (t >= beats[i].start) return beats[i];
    return beats[0];
  }
  function update(t) {
    { // camera drift: a slow push-in and pan inside every shot, parallax on the background
      const cb = beatAt(t);
      const p = Math.min(1, Math.max(0, (t - cb.start) / Math.max(0.5, cb.end - cb.start)));
      const dir = cb.index % 2 ? 1 : -1;
      world.style.transform = `translate(${dir * (p - 0.5) * 34}px,${-p * 12}px) scale(${1 + 0.045 * p})`;
      if (plate) {
        const wc = cycles.find((c) => c.b === cb && c.travel);
        if (wc && track && tileW > 0) { // foot-locked, sub-pixel GPU transform scroll
          const dist = ((t - cb.start) / wc.period) * wc.travel;
          const wrapped = ((dist % tileW) + tileW) % tileW;
          track.style.opacity = 1;
          plate.style.opacity = 0;
          track.style.transform = `translate3d(${-wrapped}px, 0px, 0px)`;
        } else {
          if (track) track.style.opacity = 0;
          plate.style.opacity = 0.95;
          plate.style.transform = `translate(${-dir * (p - 0.5) * 22}px,${p * 6}px) scale(${1.03 + 0.02 * p})`;
        }
      }
    }
    captions(t);
    heroBreath.style.transform = `scale(1,${1 + 0.003 * Math.sin(t * 1.8)})`;
    { // head: talking nods while speaking, a tilt on punch lines, still in pauses
      const cb = beatAt(t);
      const talk = t >= cb.start && t <= cb.speech_end ? 1 : 0;
      const tilt = cb.scene === "punch" || cb.scene === "words" ? 3.2 * Math.sin(Math.min(1, (t - cb.start) / 0.35) * Math.PI / 2) * (cb.index % 2 ? 1 : -1) : 0;
      const nod = talk * 0.5 * Math.sin(t * 3.3 + 1); // a slight, slow head movement while talking
      head.style.transform = `rotate(${(nod + tilt * 0.4).toFixed(2)}deg)`;
    }
    for (const a of actors) {
      if (t < a.b.start - 0.05 || t > a.b.end + 0.05) continue;
      // steady stance: no hop, no sway; only a calm breath (0.3%) on talking poses
      a.body.style.transform = a.rep ? "none" : `scale(1,${1 + 0.003 * Math.sin(t * 1.8)})`;
    }
    rays.style.transform = `rotate(${t * 4}deg)`;
    for (const d of dust) {
      const y = (((d.y0 - t * d.sp) % H) + H) % H;
      d.e.style.transform = `translate(${d.x + 18 * Math.sin(t * 0.8 + d.ph)}px,${y}px)`;
      d.e.style.opacity = 0.25 + 0.35 * (0.5 + 0.5 * Math.sin(t * 1.7 + d.ph));
    }
    const b = beatAt(t);
    const area = b.scene === "outro" ? "all" : b.scene === "words" ? "all" : b.scene === "logo" ? "chest" : "";
    const g = area ? glowFor(area) : "";
    if (g !== lastGlow) { glow.style.background = g || "none"; lastGlow = g; }
    if (area && b.scene !== "outro") glow.style.opacity = 0.35 + 0.35 * (0.5 + 0.5 * Math.sin(t * 6));
    else if (!area) glow.style.opacity = 0;
    glow.style.visibility = area ? "visible" : "hidden";
    for (const cy of cycles) {
      if (t < cy.b.start || t > cy.b.end) continue;
      const n = cy.frames.length;
      if (cy.dense) {
        // smooth: one in-between per moment; reps ease in and out at the top and the bottom
        const p = ((t - cy.b.start) / cy.period) % 1;
        let idx;
        if (cy.loop && cy.travel) {
          idx = Math.floor(p * n) % n; // walking: an even pace, every frame the same time
        } else if (cy.loop) {
          // walk: hold each drawn key pose, pass quickly through the in-betweens (reads as motion, hides ghosting)
          const K = cy.keys || 4, seg = n / K, x = p * K, k = Math.floor(x), f = x - k;
          const e = f < 0.5 ? 4 * f * f * f : 1 - 4 * (1 - f) * (1 - f) * (1 - f); // long holds on the drawn poses
          idx = Math.round(k * seg + e * seg) % n;
        } else {
          // athletic rep curve: brisk down and up with a brief natural apex, never a long frozen hold
          const tri = p < 0.5 ? p * 2 : (1 - p) * 2;
          const cos = 0.5 - 0.5 * Math.cos(p * 2 * Math.PI);
          const u = 0.55 * tri + 0.45 * cos;
          idx = Math.min(n - 1, Math.floor(u * (n - 1) + 0.5));
        }
        if (cy.shown !== idx) {
          if (cy.shown == null) cy.frames.forEach((f) => (f.style.opacity = 0)); // first frame shown: hide the rest
          else cy.frames[cy.shown].style.opacity = 0;
          cy.frames[idx].style.opacity = 1;
          cy.shown = idx;
        }
        continue;
      }
      if (n === 1) {
        const p = 0.5 - 0.5 * Math.cos((t - cy.b.start) * 2 * Math.PI / 1.4); // hold + breathe (plank)
        cy.frames[0].style.transform = `scale(1,${1 - p * 0.004})`;
      } else if (cy.card || n === 2 && !cy.seq) {
        const period = cy.period || 1.1;                      // one rep: down and back up
        const ph = ((t - cy.b.start) / period) % 1;
        const sw = cy.card ? 0.34 : 0.1;                      // cards blend; the full-body actor snaps
        const down = smooth(Math.min(1, Math.max(0, ph < 0.5 ? (ph - (0.42 - sw)) / sw : (0.92 - ph) / sw)));
        const dip = Math.sin(down * Math.PI);
        cy.frames[0].style.opacity = cy.card ? 1 : 1 - down;
        cy.frames[1].style.opacity = down;
        for (const f of cy.frames) f.style.transform = `translateY(${down * 14}px) scale(${1 + dip * 0.015},${1 - dip * 0.03})`;
      } else {
        // key poses 0..n-1 played forward then back (a full rep), holding each and blending quickly to the next
        const order = cy.loop ? [...Array(n).keys()] : [...Array(n).keys(), ...[...Array(Math.max(0, n - 2)).keys()].map((i) => n - 2 - i)];
        const period = cy.period || 1.2;
        const x = (((t - cy.b.start) / period) % 1) * order.length;
        const seg = Math.floor(x), f = x - seg;
        const a = order[seg], b2 = order[(seg + 1) % order.length];
        const blend = cy.loop ? 0.18 : 0.28;                      // short blend: reads as motion, no double image
        const mix = smooth(Math.min(1, Math.max(0, (f - (1 - blend)) / blend)));
        cy.frames.forEach((fr, i) => (fr.style.opacity = i === a ? 1 - mix : i === b2 ? mix : 0));
        const depth = cy.loop ? 0 : (a + (b2 - a) * mix) / (n - 1); // 0 = start pose, 1 = end pose
        const dip = Math.sin(depth * Math.PI);
        for (const fr of cy.frames) fr.style.transform = `translateY(${depth * 10}px) scale(${1 + dip * 0.01},${1 - dip * 0.02})`;
      }
    }
    // glow after the frame switch above, so it always sits on the frame being shown (no one-frame lag)
    for (const a of actors) {
      if (!a.glows || !a.glows.length || t < a.b.start - 0.05 || t > a.b.end + 0.05) continue;
      const pulse = (0.55 + 0.4 * (0.5 + 0.5 * Math.sin(t * 7))) * (a.b.glow === "cardio" ? 0.5 : 1);
      const on = Math.min(1, Math.max(0, (t - a.b.start - 0.25) / 0.3));
      a.glows.forEach((gl, i) => {
        if (!gl) return;
        gl.style.opacity = parseFloat(a.frames[i].style.opacity || "0") * on * pulse;
      });
    }
    for (const ty of typing) {
      const p = Math.max(0, Math.min(1, (t - ty.t0) / (ty.t1 - ty.t0)));
      const chars = Array.from(ty.text);
      const n = Math.round(chars.length * p);
      ty.e.textContent = chars.slice(0, n).join("") + (p < 1 && Math.floor(t * 4) % 2 ? "|" : "");
    }
  }
  // let every body-shaped mask load before the first frame is captured (an unloaded mask shows an unclipped glow)
  await new Promise((r) => setTimeout(r, 2500));
  window.reelDuration = R.duration;
  window.seekReel = (t) => { tl.seek(Math.min(t, tl.duration() || t), false); update(t); };
  window.seekReel(0);
  window.reelReady = true;
})().catch((e) => { window.reelError = String(e && e.stack || e); });
