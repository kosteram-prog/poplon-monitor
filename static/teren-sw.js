// Service worker strony Teren: strona, biblioteki, ostatnie dane obszarów i oglądane kafle mapy działają bez zasięgu.
// Pomiary bez zasięgu trafiają do kolejki w IndexedDB (obsługa w teren.html), nie tutaj.
const CACHE = 'teren-v15';
const CORE = ['/teren',
  'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css',
  'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js'];
const MAX_TILES = 1500;

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => Promise.all(CORE.map(u =>
    c.add(new Request(u, u.startsWith('http') ? {mode: 'no-cors'} : {})).catch(() => null)))).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

async function trimTiles(cache) {
  const keys = (await cache.keys()).filter(r => (r.url.includes('tile.openstreetmap.org') || r.url.includes('mapy.geoportal.gov.pl')));
  for (let i = 0; i < keys.length - MAX_TILES; i++) await cache.delete(keys[i]);
}

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;                       // zapisy idą przez kolejkę strony
  const url = new URL(req.url);
  const ours = url.origin === self.location.origin && (url.pathname === '/teren' || url.pathname.startsWith('/api/teren/'));
  const tile = url.hostname.endsWith('tile.openstreetmap.org') || url.hostname === 'mapy.geoportal.gov.pl';
  const lib = url.hostname === 'cdnjs.cloudflare.com';
  if (!ours && !tile && !lib) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    if (lib) { const hit = await cache.match(req); if (hit) return hit; }
    try {
      const res = await fetch(req);
      if (res.ok || res.type === 'opaque') {
        cache.put(req, res.clone());
        if (tile) trimTiles(cache);
      }
      return res;
    } catch (err) {
      const hit = await cache.match(req, {ignoreVary: true});
      if (hit) return hit;
      if (ours && url.pathname.startsWith('/api/'))
        return new Response(JSON.stringify({detail: 'Brak zasięgu i brak zapisanej kopii'}), {status: 503, headers: {'Content-Type': 'application/json'}});
      throw err;
    }
  })());
});
