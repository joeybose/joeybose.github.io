(() => {
  const weeks = Array.from(document.querySelectorAll('#schedule details'));
  const expand = document.getElementById('expand');
  const allOpen = () => weeks.every(week => week.open);
  function syncButton() {
    const expanded = allOpen();
    expand.textContent = expanded ? 'Collapse all' : 'Expand all';
    expand.classList.toggle('collapse', expanded);
  }
  function showWeek() {
    const current = weeks.find(week => '#' + week.id === location.hash);
    if (current) current.open = true;
  }
  showWeek();
  window.addEventListener('hashchange', showWeek);
  weeks.forEach(week => week.addEventListener('toggle', syncButton));
  expand.addEventListener('click', () => {
    const open = !allOpen();
    weeks.forEach(week => week.open = open);
    syncButton();
  });
  syncButton();
  expand.hidden = false;
  let printed;
  window.addEventListener('beforeprint', () => {
    printed = weeks.map(week => week.open);
    weeks.forEach(week => week.open = true);
  });
  window.addEventListener('afterprint', () => {
    if (printed) weeks.forEach((week, i) => week.open = printed[i]);
  });

  // A deterministic illustration of a coupling between a Gaussian and two crescents.
  const figure = document.getElementById('transport');
  const canvas = figure.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const slider = document.getElementById('time');
  const play = document.getElementById('play');
  const value = figure.querySelector('output');
  const background = document.createElement('canvas');
  const base = background.getContext('2d');
  let seed = 2027;
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const tracks = Array.from({length: 950}, () => {
    const u = normal(), v = normal(), side = v > 0 ? 1 : -1;
    const angle = Math.PI / (1 + Math.exp(-1.65 * u));
    const x = -side * 37 - 78 * Math.cos(angle) + normal() * 6.7;
    const y = -side * (17 + 116 * Math.sin(angle)) + normal() * 7.5;
    return {
      x0: 112 + u * 29, y0: 210 - v * 40,
      x1: 474 + .96*x + .28*y, y1: 186 + .96*y - .28*x,
      bend: -31 + 16 * u - 4 * v,
      sway: 25 + 14 * v,
      colour: side > 0 ? '#275ac4' : '#b34c32',
      radius: 1 + random() * 1.6
    };
  });
  function point(p,t) {
    const wave = Math.sin(t * Math.PI);
    const w = t*t*(3-2*t);
    const horizontal = p.x0*(1-t) + p.x1*t + 18*wave;
    const vertical = p.y0*(1-w) + p.y1*w + p.bend*wave - p.sway*Math.sin(2*Math.PI*t);
    return [310 + .97*(horizontal - 310), 198 + .91*(vertical - 198)];
  }
  function dot(context,xy,r) {
    context.beginPath();
    context.arc(xy[0],xy[1],r,0,Math.PI*2);
    context.fill();
  }
  function drawPaths() {
    const scale = Math.min(3, Math.max(1, canvas.clientWidth * devicePixelRatio / 620));
    canvas.width = background.width = Math.round(620 * scale);
    canvas.height = background.height = Math.round(396 * scale);
    base.scale(scale,scale);
    for (const p of tracks) {
      base.strokeStyle = p.colour;
      base.globalAlpha = .09;
      base.lineWidth = .72;
      base.beginPath();
      for (let i=0; i<=60; i++) base.lineTo(...point(p,i/60));
      base.stroke();
    }
    for (const p of tracks) {
      base.fillStyle = '#263e76';
      base.globalAlpha = .5;
      dot(base,point(p,0),p.radius*.82);
      base.fillStyle = p.colour;
      base.globalAlpha = .76;
      dot(base,point(p,1),p.radius);
    }
    draw();
  }
  function draw() {
    const t = slider.valueAsNumber / 100;
    value.textContent = 'τ = ' + t.toFixed(2);
    slider.style.setProperty('--t', slider.value + '%');
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(background,0,0);
    ctx.save();
    ctx.scale(canvas.width / 620, canvas.height / 396);
    ctx.globalAlpha = .86;
    for (const p of tracks) {
      ctx.fillStyle = p.colour;
      dot(ctx,point(p,t),p.radius*.98);
    }
    ctx.restore();
  }
  let frame = 0;
  function pause() {
    cancelAnimationFrame(frame);
    frame = 0;
    play.classList.remove('playing');
    play.setAttribute('aria-label', 'Play transport animation');
  }
  play.addEventListener('click', () => {
    if (frame) return pause();
    play.classList.add('playing');
    play.setAttribute('aria-label', 'Pause transport animation');
    const start = performance.now() - (slider.valueAsNumber % 100)*60;
    function tick(now) {
      slider.value = Math.min(100, (now-start)/60);
      draw();
      if (slider.valueAsNumber === 100) pause();
      else frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  });
  slider.addEventListener('input', () => { pause(); draw(); });
  figure.hidden = false;
  drawPaths();
  new ResizeObserver(drawPaths).observe(canvas);
})();
