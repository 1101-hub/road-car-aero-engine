/* Shared by recommend.html and flow_explorer.html.

   Tunnel: draws a solved flow field as a smoke tunnel.
     - Smoke lines are integrated through the solver's velocity field.
     - The car's outline is the outline the solver used. Wheels, windows, lights
       and road are drawn on top so it reads as a car; they are not in the solution.
     - Behind the separation point the model has one constant pressure and no
       velocities, so the curls there are a sketch. Their strength follows
       wakeRatio, the model's wake drag relative to the standard car. */
"use strict";

function decodeI16(b64){
  const raw = atob(b64), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Int16Array(bytes.buffer);
}
function decodeU8(b64){
  const raw = atob(b64), out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

/* Drawn-on details per body type, in body lengths. y values are for an outline
   running from `belly` to `roof` and are stretched to the car's own outline. */
const CAR_ART = {
  hatchback:{belly:.0354, roof:.3938, r:.080, wheels:[.185,.815], pillars:[.605,.795],
    glass:[[.318,.262],[.460,.370],[.885,.370],[.935,.330],[.925,.262]],
    lamp:[[.030,.190],[.105,.212],[.118,.198],[.046,.172]], tail:[[.972,.272],[.9985,.262],[1,.205],[.978,.212]],
    spoiler:[[.920,.394],[1.012,.392],[1.012,.379],[.960,.372]]},
  sedan:{belly:.0262, roof:.3273, r:.071, wheels:[.195,.772], pillars:[.590,.760],
    glass:[[.324,.220],[.468,.306],[.735,.306],[.822,.284],[.872,.220]],
    lamp:[[.030,.160],[.105,.178],[.118,.165],[.046,.145]], tail:[[.950,.226],[.990,.214],[.998,.175],[.958,.186]],
    spoiler:[[.925,.258],[1.005,.262],[1.005,.249],[.958,.236]]},
  suv:{belly:.0483, roof:.4022, r:.088, wheels:[.190,.818], pillars:[.605,.795],
    glass:[[.318,.268],[.458,.378],[.888,.378],[.935,.345],[.925,.268]],
    lamp:[[.030,.196],[.105,.218],[.118,.202],[.046,.178]], tail:[[.974,.292],[.9985,.280],[1,.215],[.980,.222]],
    spoiler:[[.920,.402],[1.012,.400],[1.012,.387],[.960,.380]]},
};
const PART_NAMES = {wheel_covers:"Wheel covers", underbody_panel:"Underbody panel", front_splitter:"Front splitter",
  side_skirts:"Side skirts", rear_spoiler:"Rear spoiler", rear_diffuser:"Rear diffuser"};

class Tunnel{
  constructor(canvas, opts){
    this.cv = canvas; this.ctx = canvas.getContext("2d");
    this.opts = Object.assign({labels:true, notes:false}, opts);
    this.parts = new Set(); this.hot = null; this.wakeRatio = 1;
    this.field = false; this.notes = this.opts.notes; this.t = 0; this.last = 0;
    this.playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.visible = true;
    this.curls = Array.from({length:26}, (_, i) => ({u:(i*.7549)%1, v:(i*.5698+.2)%1, r:.018+.030*((i*.3819)%1), s:((i*.5698+.2)%1) > .5 ? 1 : -1}));
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    new IntersectionObserver(e => { this.visible = e[0].isIntersecting; if (this.visible) this.kick(); }).observe(canvas);
    if (document.fonts) document.fonts.ready.then(() => this.draw());
  }
  setScene(s){ this.s = s; this.trace(); this.fieldImg = null; this.resize(); this.kick(); }
  set(props){ Object.assign(this, props); this.draw(); this.kick(); }

  resize(){
    if (!this.s) return;
    const w = this.cv.parentElement.clientWidth; if (!w) return;
    const narrow = w < 560, v = narrow ? (this.opts.viewNarrow || [-.14,1.34,-.05,.53]) : (this.opts.view || [-.27,1.52,-.125,.59]);
    const k = w / (v[1]-v[0]), h = Math.round(k * (v[3]-v[2])), d = Math.min(devicePixelRatio || 1, 2);
    this.w = w; this.h = h; this.k = k; this.v = v; this.narrow = narrow;
    this.cv.width = Math.round(w*d); this.cv.height = Math.round(h*d); this.cv.style.height = h + "px";
    this.d = d; this.draw();
  }
  X(x){ return (x - this.v[0]) * this.k; }
  Y(y){ return (this.v[3] - y) * this.k; }

  /* bilinear sample; returns the mask (0 flow, 1 body, 2 wake) */
  sample(x, y, out){
    const {g, U, V, M, q} = this.s;
    const fx = (x-g.x_lo)/(g.x_hi-g.x_lo)*(g.nx-1), fy = (y-g.y_lo)/(g.y_hi-g.y_lo)*(g.ny-1);
    if (fx < 0 || fy < 0 || fx >= g.nx-1 || fy >= g.ny-1){ out[0] = 1; out[1] = 0; return 3; }
    const ix = fx|0, iy = fy|0, a = fx-ix, b = fy-iy, i = iy*g.nx+ix, j = i+g.nx;
    out[0] = ((U[i]*(1-a)+U[i+1]*a)*(1-b) + (U[j]*(1-a)+U[j+1]*a)*b)/q;
    out[1] = ((V[i]*(1-a)+V[i+1]*a)*(1-b) + (V[j]*(1-a)+V[j+1]*a)*b)/q;
    return M[Math.round(fy)*g.nx+Math.round(fx)];
  }
  trace(){
    const g = this.s.g, o = [0,0], DT = .006;
    this.lines = [];
    for (let y0 = g.y_lo + .012; y0 < g.y_hi - .01; y0 += .0235){
      const xs = [], ys = []; let x = g.x_lo + .004, y = y0;
      for (let n = 0; n < 900; n++){
        const m = this.sample(x, y, o);
        if (m) break;
        xs.push(x); ys.push(y);
        const mx = x + o[0]*DT/2, my = y + o[1]*DT/2;
        if (this.sample(mx, my, o) === 1) break;
        x += o[0]*DT; y += o[1]*DT;
      }
      if (xs.length > 30) this.lines.push({xs, ys, n:xs.length, ph:(this.lines.length*.618)%1});
    }
  }
  kick(){
    if (this.raf || !this.playing || !this.visible || !this.s) return;
    this.last = performance.now();
    const step = now => {
      this.raf = 0;
      if (!this.playing || !this.visible) return;
      this.t += Math.min(now - this.last, 60)/1000; this.last = now;
      this.draw(); this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  poly(pts, close=true){
    const c = this.ctx; c.beginPath();
    pts.forEach((p, i) => i ? c.lineTo(this.X(p[0]), this.Y(p[1])) : c.moveTo(this.X(p[0]), this.Y(p[1])));
    if (close) c.closePath();
  }
  fieldImage(){
    const {g, U, V, M, q} = this.s, oc = document.createElement("canvas");
    oc.width = g.nx; oc.height = g.ny;
    const o = oc.getContext("2d"), im = o.createImageData(g.nx, g.ny), base = [14,23,28];
    for (let iy = 0; iy < g.ny; iy++) for (let ix = 0; ix < g.nx; ix++){
      const k = (g.ny-1-iy)*g.nx+ix, d = (iy*g.nx+ix)*4; let c = base, t = 0;
      if (M[k] === 0){
        const u = U[k]/q, v = V[k]/q, cp = 1-(u*u+v*v);
        c = cp >= 0 ? [240,120,52] : [62,150,214];
        t = Math.pow(Math.min(Math.abs(cp)/(cp >= 0 ? 1 : 1.4), 1), .8)*.9;
      }
      for (let n = 0; n < 3; n++) im.data[d+n] = base[n]+(c[n]-base[n])*t;
      im.data[d+3] = 255;
    }
    o.putImageData(im, 0, 0); return oc;
  }

  draw(){
    if (!this.s || !this.w) return;
    const c = this.ctx, {g} = this.s;
    c.setTransform(this.d, 0, 0, this.d, 0, 0);
    c.fillStyle = "#0E171C"; c.fillRect(0, 0, this.w, this.h);
    if (this.field){
      this.fieldImg = this.fieldImg || this.fieldImage();
      c.drawImage(this.fieldImg, this.X(g.x_lo), this.Y(g.y_hi), (g.x_hi-g.x_lo)*this.k, (g.y_hi-g.y_lo)*this.k);
    }
    this.drawSmoke(); this.drawWake(); this.drawRoad(); this.drawCar();
    if (this.opts.labels && this.w >= 700) this.drawLabels();
    if (this.notes) this.drawNotes();
  }
  drawSmoke(){
    const c = this.ctx;
    c.lineJoin = c.lineCap = "round";
    c.lineWidth = this.narrow ? 1 : 1.4;
    c.strokeStyle = this.field ? "rgba(255,255,255,.26)" : "rgba(206,222,227,.24)";
    c.beginPath();
    for (const l of this.lines) for (let i = 0; i < l.n; i += 3) i ? c.lineTo(this.X(l.xs[i]), this.Y(l.ys[i])) : c.moveTo(this.X(l.xs[i]), this.Y(l.ys[i]));
    c.stroke();
    /* puffs move by solver time, so they bunch up where the air is slow */
    const PERIOD = 92, TAIL = 34, head = this.t*62;
    c.lineWidth = this.narrow ? 1.5 : 2.2;
    for (let q = 0; q < 4; q++){
      c.strokeStyle = "rgba(244,250,251," + (.16 + q*.2) + ")";
      c.beginPath();
      for (const l of this.lines){
        for (let h = (head + l.ph*PERIOD) % PERIOD; h < l.n + TAIL; h += PERIOD){
          const a = Math.max(0, Math.round(h - TAIL + q*TAIL/4)), b = Math.min(l.n-1, Math.round(h - TAIL + (q+1)*TAIL/4));
          if (b <= a) continue;
          c.moveTo(this.X(l.xs[a]), this.Y(l.ys[a]));
          for (let i = a+2; i < b; i += 2) c.lineTo(this.X(l.xs[i]), this.Y(l.ys[i]));
          c.lineTo(this.X(l.xs[b]), this.Y(l.ys[b]));
        }
      }
      c.stroke();
    }
  }
  drawWake(){
    const c = this.ctx, s = this.s, x0 = s.sep[0], y1 = s.sep[1], end = this.v[1], span = end - x0;
    const top = x => y1 + (x-x0)*.055, bot = x => s.belly + .012 + Math.max(0, x-1)*.02, R = this.wakeRatio;
    const gr = c.createLinearGradient(this.X(x0), 0, this.X(x0 + span*.95), 0);
    gr.addColorStop(0, "rgba(150,170,178," + .34*R + ")"); gr.addColorStop(1, "rgba(150,170,178,0)");
    this.poly([[x0,y1],[end,top(end)],[end,bot(end)],[.96,bot(.96)]]); c.fillStyle = gr; c.fill();
    c.lineWidth = this.narrow ? 1.1 : 1.5;
    for (const e of this.curls){
      const u = (e.u + this.t*.075) % 1, x = Math.max(x0, .985) + u*(end-.985), t = top(x), b = bot(x);
      const y = b + .02 + e.v*(t-b-.04), r = e.r*(.6+u*1.1)*(.45+.55*R)*this.k, a0 = this.t*1.5*e.s + e.v*40;
      c.strokeStyle = "rgba(214,226,230," + .5*Math.pow(1-u,1.1)*Math.min(1,u*12)*R + ")";
      /* a short spiral, so it reads as a curl of smoke and not a ring */
      c.beginPath();
      for (let n = 0; n <= 16; n++){ const q = a0 + e.s*n*.27, m = r*(.25+.75*n/16), px = this.X(x)+Math.cos(q)*m*1.25, py = this.Y(y)+Math.sin(q)*m;
        n ? c.lineTo(px, py) : c.moveTo(px, py); }
      c.stroke();
    }
  }
  drawRoad(){
    const c = this.ctx, y = this.Y(0);
    c.fillStyle = "#1D292F"; c.fillRect(0, y, this.w, this.h-y);
    c.fillStyle = "#5C6B72"; c.fillRect(0, y, this.w, 1.5);
  }
  map(art){ const s = this.s, m = (s.roof-s.belly)/(art.roof-art.belly); return p => [p[0], s.belly+(p[1]-art.belly)*m]; }
  shapes(){
    const s = this.s, a = CAR_ART[s.arch], b = s.belly, [f,r] = a.wheels, R = a.r*1.22;
    return {
      underbody_panel:[[f+R,b+.002],[r-R,b+.002],[r-R,b-.012],[f+R,b-.012]],
      side_skirts:[[f+R,b+.040],[r-R,b+.040],[r-R+.004,b+.010],[f+R-.004,b+.010]],
      front_splitter:[[.030,b+.026],[.085,b+.004],[.085,b-.008],[-.022,b+.006],[-.022,b+.016]],
      rear_diffuser:[[r+R*.92,b+.002],[1.004,b+.046],[1.012,b+.030],[r+R*.92,b-.012]],
      rear_spoiler:a.spoiler.map(this.map(a)),
    };
  }
  drawCar(){
    const c = this.ctx, s = this.s, a = CAR_ART[s.arch], map = this.map(a), k = this.k, X = x => this.X(x), Y = y => this.Y(y);
    const Yel = "#FFC61A", shapes = this.shapes();
    /* shadow on the road */
    c.fillStyle = "rgba(4,8,10,.55)"; c.beginPath(); c.ellipse(X(.5), Y(-.004), .5*k, .012*k, 0, 0, 7); c.fill();
    /* body */
    this.poly(s.body);
    const gr = c.createLinearGradient(0, Y(s.roof), 0, Y(s.belly));
    gr.addColorStop(0, "#FFFFFF"); gr.addColorStop(.5, "#E3E9EA"); gr.addColorStop(.62, "#C9D3D6"); gr.addColorStop(1, "#8E9CA2");
    c.fillStyle = gr; c.fill();
    c.save(); this.poly(s.body); c.clip();
    /* glass and pillars */
    this.poly(a.glass.map(map)); c.fillStyle = "#1B2A32"; c.lineJoin = "round"; c.fill();
    c.strokeStyle = "#1B2A32"; c.lineWidth = .010*k; c.stroke();
    c.strokeStyle = "#E3E9EA"; c.lineWidth = .013*k; c.lineCap = "butt";
    for (const p of a.pillars){ c.beginPath(); c.moveTo(X(p), Y(map([0,a.glass[1][1]+.01])[1])); c.lineTo(X(p+.008), Y(map([0,a.glass[0][1]-.008])[1])); c.stroke(); }
    /* door lines, handles, sill */
    const waist = map([0,a.glass[0][1]-.012])[1], sill = s.belly+.042;
    c.strokeStyle = "rgba(60,76,84,.55)"; c.lineWidth = Math.max(1, .0028*k);
    for (const x of [a.glass[0][0]+.045, a.pillars[0]+.008]){ c.beginPath(); c.moveTo(X(x), Y(waist)); c.lineTo(X(x+.004), Y(sill)); c.stroke(); }
    c.beginPath(); c.moveTo(X(a.pillars[1]+.006), Y(waist)); c.quadraticCurveTo(X(a.pillars[1]+.006), Y(waist-.05), X(a.wheels[1]-a.r*.75), Y(a.r*2.05)); c.stroke();
    c.beginPath(); c.moveTo(X(a.wheels[0]+a.r), Y(sill)); c.lineTo(X(a.wheels[1]-a.r), Y(sill)); c.stroke();
    c.fillStyle = "rgba(60,76,84,.75)";
    for (const x of [a.pillars[0]-.055, a.pillars[1]-.052]) c.fillRect(X(x), Y(waist-.020), .034*k, .007*k);
    this.poly(a.lamp.map(map)); c.fillStyle = "#fff"; c.fill(); c.strokeStyle = "#7C8A90"; c.stroke();
    this.poly(a.tail.map(map)); c.fillStyle = "#C8372D"; c.fill();
    /* wheel arches */
    c.fillStyle = "#0B1215";
    for (const x of a.wheels){ c.beginPath(); c.arc(X(x), Y(a.r), a.r*1.17*k, 0, 7); c.fill(); }
    c.restore();
    /* wheels */
    const covers = this.parts.has("wheel_covers"), hotCover = this.hot === "wheel_covers";
    for (const x of a.wheels){
      const cx = X(x), cy = Y(a.r), r = a.r*k;
      c.fillStyle = "#05090B"; c.beginPath(); c.arc(cx, cy, r, 0, 7); c.fill();
      c.strokeStyle = "#39474D"; c.lineWidth = Math.max(1, r*.05); c.beginPath(); c.arc(cx, cy, r*.95, 0, 7); c.stroke();
      if (covers){
        c.fillStyle = Yel; c.beginPath(); c.arc(cx, cy, r*.74, 0, 7); c.fill();
        c.strokeStyle = "rgba(17,25,29,.55)"; c.lineWidth = Math.max(1, r*.035);
        c.beginPath(); c.arc(cx, cy, r*.55, 0, 7); c.stroke();
        c.fillStyle = "#11191D"; c.beginPath(); c.arc(cx, cy, r*.10, 0, 7); c.fill();
      } else {
        c.strokeStyle = "#AEBABE"; c.lineWidth = r*.09; c.beginPath(); c.arc(cx, cy, r*.68, 0, 7); c.stroke();
        c.lineWidth = r*.13; c.beginPath();
        for (let i = 0; i < 5; i++){ const q = this.t*2.4*(this.playing?1:0) + i*1.2566; c.moveTo(cx, cy); c.lineTo(cx-Math.cos(q)*r*.66, cy-Math.sin(q)*r*.66); }
        c.stroke(); c.fillStyle = "#AEBABE"; c.beginPath(); c.arc(cx, cy, r*.16, 0, 7); c.fill();
      }
      if (hotCover){ c.strokeStyle = covers ? "#fff" : Yel; c.lineWidth = 2.5; c.beginPath(); c.arc(cx, cy, r*.84, 0, 7); c.stroke(); }
    }
    /* fitted parts */
    for (const id in shapes){
      const on = this.parts.has(id), hot = this.hot === id;
      if (!on && !hot) continue;
      this.poly(shapes[id]);
      if (on){ c.fillStyle = Yel; c.fill(); c.strokeStyle = hot ? "#fff" : "#11191D"; c.lineWidth = hot ? 2 : 1; c.stroke(); }
      else { c.strokeStyle = Yel; c.lineWidth = 2; c.setLineDash([5,4]); c.stroke(); c.setLineDash([]); }
    }
  }
  drawLabels(){
    const c = this.ctx, s = this.s, a = CAR_ART[s.arch], b = s.belly, [f,r] = a.wheels;
    const at = {front_splitter:[-.022,-.095,b+.004], wheel_covers:[f,.182,a.r*.3], underbody_panel:[.445,.445,b-.010],
                side_skirts:[.700,.700,b+.012], rear_diffuser:[.965,.965,b+.018]};
    c.font = "600 15px 'Anek Latin',sans-serif"; c.textAlign = "center"; c.textBaseline = "middle";
    for (const id in PART_NAMES){
      if (!this.parts.has(id) && this.hot !== id) continue;
      const on = this.parts.has(id);
      c.strokeStyle = c.fillStyle = on ? "#FFC61A" : "#C9D3D6"; c.lineWidth = 1.5;
      if (id === "rear_spoiler"){
        const p = this.map(a)(a.spoiler[1]), x = this.X(p[0]), y = this.Y(p[1]);
        c.beginPath(); c.moveTo(x, y-3); c.lineTo(x+18, y-24); c.stroke();
        c.textAlign = "left"; c.fillText(PART_NAMES[id], x+22, y-30); c.textAlign = "center"; continue;
      }
      const [x0,x1,y] = at[id];
      c.beginPath(); c.moveTo(this.X(x0), this.Y(y)); c.lineTo(this.X(x1), this.Y(-.052)); c.stroke();
      c.fillText(PART_NAMES[id], this.X(x1), this.Y(-.081));
    }
  }
  drawNotes(){
    const c = this.ctx, s = this.s, small = this.narrow;
    c.font = "550 " + (small ? 13 : 16) + "px 'Anek Latin',sans-serif"; c.textBaseline = "middle"; c.lineWidth = 1.5;
    const mark = (p, dx, dy, text, align) => {
      const x = this.X(p[0]), y = this.Y(p[1]);
      c.fillStyle = c.strokeStyle = "#fff";
      c.beginPath(); c.arc(x, y, 4.5, 0, 7); c.fill();
      c.beginPath(); c.moveTo(x, y); c.lineTo(x+dx, y+dy); c.stroke();
      c.textAlign = align; const w = c.measureText(text).width, tx = x+dx, ty = y+dy-11;
      c.fillStyle = "rgba(14,23,28,.82)"; c.fillRect(tx-(align==="center"?w/2:align==="right"?w:0)-6, ty-12, w+12, 22);
      c.fillStyle = "#fff"; c.fillText(text, tx, ty);
    };
    mark(s.stag, small?4:-30, small?-34:-70, small?"Air stops":"Air stops here and pushes back", small?"left":"center");
    mark(s.sep, small?10:26, small?-20:-34, small?"Air lets go":"Air lets go of the car here", small?"center":"left");
  }
}

/* Drag table: one row per source, the part you remove shown in yellow. */
const DRAG_ROWS = [["pressure","Low pressure behind the car"],["wheels","Turning wheels"],["underbody","Rough underside"],
  ["friction","Air rubbing along the body"],["cooling","Air through the radiator"],["mirrors","Mirrors, rails and gaps"]];
function dragTable(before, after){
  const total = DRAG_ROWS.reduce((t,[k]) => t+before[k], 0), max = Math.max(...DRAG_ROWS.map(([k]) => before[k])), any = !!after;
  return '<table class="drag"><thead><tr><th scope="col">Source</th><th scope="col"><span class="sr">Size</span></th>'
    + '<th scope="col" class="val">Share</th>' + (any ? '<th scope="col" class="cut">Your parts</th>' : "") + "</tr></thead><tbody>"
    + DRAG_ROWS.map(([k,name]) => {
      const b = before[k], a = any ? after[k] : b, cut = b-a, has = cut > 1e-4;
      return '<tr><th scope="row">' + name + '</th><td><div class="bar"><i' + (has ? ' class="has-cut"' : "") + ' style="width:' + (a/max*100).toFixed(1) + '%"></i>'
        + (has ? '<b style="width:' + (cut/max*100).toFixed(1) + '%"></b>' : "") + '</div></td><td class="val">' + Math.round(b/total*100) + "%</td>"
        + (any ? '<td class="cut">' + (has ? "\u2212" + Math.round(cut/b*100) + "%" : "") + "</td>" : "") + "</tr>";
    }).join("") + "</tbody></table>";
}
