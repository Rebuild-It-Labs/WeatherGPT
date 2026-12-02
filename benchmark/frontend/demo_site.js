'use strict';
/**
 * Built-in demo site used by the frontend benchmarks when no real --url is reachable
 * (and handy as a known-good target for checking that the measurements themselves are sane).
 *
 *   /                 storefront page (LCP image, 60 cards, deferred JS)
 *                       ?cls=1      inject a late banner  -> measurable layout shift
 *                       ?busy=400   block the main thread for 400 ms after load -> long task / TBT / later TTI
 *   /stress           rendering stress harness (window.__stress: renderList, startUpdates, stopUpdates, scrollAll)
 *   /app              API-client demo with timeout + error UI + retry button (window.app.load())
 *   /api/items        JSON list        ?n=20&delay=30
 *   /api/items/:id    JSON item
 *   /api/slow         responds after 3 s
 *   /api/flaky        503 for ~30 % of requests
 *   /api/fail         always 500
 *   /health           200 ok
 *
 * Standalone:  node demo_site.js [port]
 */
const http = require('http');

const CSS = `*{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;color:#222}header{padding:16px 24px;background:#0b5}
h1{margin:0;font-size:22px;color:#fff}main{padding:16px 24px}#hero{display:block;width:100%;max-width:1200px;height:auto;aspect-ratio:3/1}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin-top:16px;min-height:600px}
.card{border:1px solid #ddd;border-radius:8px;padding:12px;height:90px}.row{display:flex;gap:12px;height:24px;line-height:24px;border-bottom:1px solid #eee}
#list{height:70vh;overflow:auto;border:1px solid #ccc}.error{padding:12px;margin:12px 0;background:#fee;border:1px solid #c33;color:#900}
#banner{background:#fc0;padding:40px;text-align:center}`;

const APP_JS = `
(function(){
  var q = new URLSearchParams(location.search);
  fetch('/api/items?n=60&delay=40').then(function(r){return r.json()}).then(function(d){
    var g = document.getElementById('grid'); var html = '';
    d.items.forEach(function(it){ html += '<div class="card"><b>'+it.name+'</b><br>$'+it.price.toFixed(2)+'</div>'; });
    g.innerHTML = html;
  });
  if (q.get('cls')) setTimeout(function(){
    var b = document.createElement('div'); b.id = 'banner'; b.textContent = 'Late promo banner';
    document.body.insertBefore(b, document.body.firstChild);
  }, 800);
  if (q.get('busy')) setTimeout(function(){ var end = performance.now() + Number(q.get('busy')); while (performance.now() < end) {} }, 300);
})();`;

const INDEX = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Benchmark Demo Storefront</title><link rel="stylesheet" href="/assets/styles.css"></head><body>
<header><h1>Benchmark Demo Storefront</h1></header><main>
<img id="hero" src="/assets/hero.svg" width="1200" height="400" alt="hero"><section id="grid"></section></main>
<script src="/assets/app.js" defer></script></body></html>`;

const STRESS = `<!doctype html><html><head><meta charset="utf-8"><title>Stress</title><link rel="stylesheet" href="/assets/styles.css"></head>
<body><header><h1>Rendering stress harness</h1></header><main><div id="list"></div><div id="cells"></div></main><script>
(function(){
  var raf = 0, state = [], cellEls = [], mode = 'diff';
  window.__stress = {
    renderList: function(n){            // render n rows in one go; returns blocking time in ms
      var c = document.getElementById('list'); c.innerHTML = ''; var t0 = performance.now(), f = document.createDocumentFragment();
      for (var i = 0; i < n; i++){ var d = document.createElement('div'); d.className = 'row';
        d.innerHTML = '<span>#'+i+'</span><b>Item '+i+'</b><i>'+((i*37)%1000)+'</i>'; f.appendChild(d); }
      c.appendChild(f); return performance.now() - t0;
    },
    startUpdates: function(cells, perFrame, m){   // rapid state updates: perFrame cell changes on every animation frame
      mode = m || 'diff'; var host = document.getElementById('cells'); host.innerHTML = ''; state = []; cellEls = [];
      for (var i = 0; i < cells; i++){ state.push(0); var s = document.createElement('span'); s.textContent = '0'; s.style.cssText = 'display:inline-block;width:40px'; host.appendChild(s); cellEls.push(s); }
      (function tick(){
        for (var k = 0; k < perFrame; k++){ var idx = (Math.random() * cells) | 0; state[idx]++; if (mode === 'diff') cellEls[idx].textContent = state[idx]; }
        if (mode === 'naive'){ host.innerHTML = state.map(function(v){ return '<span style="display:inline-block;width:40px">'+v+'</span>'; }).join(''); }
        raf = requestAnimationFrame(tick);
      })();
    },
    stopUpdates: function(){ cancelAnimationFrame(raf); },
    scrollAll: function(steps, stepPx){  // scroll the list container step by step, one step per frame
      return new Promise(function(res){ var c = document.getElementById('list'), i = 0;
        (function s(){ c.scrollTop += stepPx; if (++i < steps) requestAnimationFrame(s); else res(c.scrollTop); })(); });
    }
  };
})();
</script></body></html>`;

const APP = `<!doctype html><html><head><meta charset="utf-8"><title>API client demo</title><link rel="stylesheet" href="/assets/styles.css"></head>
<body><header><h1>API client demo</h1></header><main>
<button id="reload" type="button">Load data</button><button id="retry" type="button" hidden>Retry</button>
<div id="status" aria-live="polite"></div><ul id="items"></ul></main><script>
(function(){
  var TIMEOUT = 2000;
  function api(path){
    var ctl = new AbortController(), t = setTimeout(function(){ ctl.abort(); }, TIMEOUT);
    return fetch(path, { signal: ctl.signal }).then(function(r){
      clearTimeout(t);
      if (!r.ok) { var e = new Error('HTTP ' + r.status); e.status = r.status; throw e; }
      return r.json();
    }, function(e){ clearTimeout(t); throw e; });
  }
  function showError(msg){
    var s = document.getElementById('status'); s.innerHTML = '<div class="error" role="alert" data-testid="error"></div>';
    s.firstChild.textContent = msg; document.getElementById('retry').hidden = false;
  }
  window.app = { load: function(){
    document.getElementById('status').textContent = 'Loading...'; document.getElementById('retry').hidden = true;
    return api('/api/items?n=10&delay=20').then(function(d){
      if (!d || !Array.isArray(d.items)) throw new Error('Unexpected response shape');
      document.getElementById('status').textContent = '';
      document.getElementById('items').innerHTML = d.items.map(function(i){ return '<li>'+i.name+'</li>'; }).join('');
    }).catch(function(e){
      showError(e.name === 'AbortError' ? 'Request timed out. Please retry.' : e.message === 'Failed to fetch' ? 'You appear to be offline.' : 'Something went wrong: ' + e.message);
    });
  }};
  document.getElementById('retry').onclick = document.getElementById('reload').onclick = window.app.load;
  window.app.load();
})();
</script></body></html>`;

// Hero image: many shapes so it is detailed enough (> ~0.05 bits/pixel) to count as an LCP candidate;
// Chromium ignores very low-entropy images when picking the Largest Contentful Paint element.
const HERO = (() => {
  let seed = 42;
  const r = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  let shapes = '';
  for (let i = 0; i < 260; i++) {
    shapes += `<circle cx="${(r() * 1200).toFixed(1)}" cy="${(r() * 400).toFixed(1)}" r="${(6 + r() * 40).toFixed(1)}" ` +
      `fill="hsl(${Math.round(r() * 360)},70%,${Math.round(35 + r() * 35)}%)" fill-opacity="${(0.3 + r() * 0.6).toFixed(2)}"/>`;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="400" viewBox="0 0 1200 400"><rect width="1200" height="400" fill="#06c"/>${shapes}` +
    '<text x="60" y="220" font-size="72" fill="#fff" font-family="sans-serif">Hero image</text></svg>';
})();

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startDemoServer({ port = 0, host = '127.0.0.1' } = {}) {
  const server = http.createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x');
    const send = (code, type, body, extra = {}) => { res.writeHead(code, { 'Content-Type': type, 'Cache-Control': 'no-store', ...extra }); res.end(body); };
    const json = (code, obj) => send(code, 'application/json', JSON.stringify(obj));
    const delay = Number(u.searchParams.get('delay') || 0);
    try {
      switch (u.pathname) {
        case '/': return send(200, 'text/html; charset=utf-8', INDEX);
        case '/stress': return send(200, 'text/html; charset=utf-8', STRESS);
        case '/app': return send(200, 'text/html; charset=utf-8', APP);
        case '/assets/styles.css': await sleep(20); return send(200, 'text/css', CSS);
        case '/assets/app.js': await sleep(10); return send(200, 'application/javascript', APP_JS);
        case '/assets/hero.svg': await sleep(60); return send(200, 'image/svg+xml', HERO);
        case '/health': return json(200, { status: 'ok' });
        case '/api/slow': await sleep(3000); return json(200, { items: [] });
        case '/api/fail': return json(500, { error: 'boom' });
        case '/api/flaky': return Math.random() < 0.3 ? json(503, { error: 'unavailable' }) : json(200, { items: [] });
        case '/api/items': {
          await sleep(delay || 15 + Math.random() * 25);
          const n = Math.min(500, Number(u.searchParams.get('n') || 20));
          return json(200, { items: Array.from({ length: n }, (_, i) => ({ id: i + 1, name: `item-${i + 1}`, price: (i + 1) * 1.5 })) });
        }
        default: {
          const m = u.pathname.match(/^\/api\/items\/(\d+)$/);
          if (m) { await sleep(10 + Math.random() * 15); return json(200, { id: Number(m[1]), name: `item-${m[1]}`, price: Number(m[1]) * 1.5 }); }
          return json(404, { error: 'not found' });
        }
      }
    } catch (e) { json(500, { error: String(e) }); }
  });
  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(port, host, () => {
      const p = server.address().port;
      resolve({ url: `http://${host}:${p}`, port: p, close: () => new Promise((r) => { server.closeAllConnections?.(); server.close(() => r()); }) });
    });
  });
}

module.exports = { startDemoServer };

if (require.main === module) {
  startDemoServer({ port: Number(process.argv[2] || 3000) }).then((s) => console.log(`Demo site on ${s.url}  (Ctrl+C to stop)`));
}
