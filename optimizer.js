// TinyBERT case from github.com/Solgio/Linear-Programming-HAQ (dataset_tinybert.csv, synthetic data).
// Six layers and four precisions give 4,096 combinations, so exhaustive search is exact and instant.
const PRECISIONS = ['FP32', 'FP16', 'INT8', 'INT4'];
const LAYERS = [
  { name: 'Embedding',   sensitive: true,  mem: [20, 10, 5, 2.5],    lat: [2, 1.2, 0.8, 1.5], deg: [0, 0.1, 1.2, 5.5], act: [12, 6, 3, 1.5] },
  { name: 'Attention 1', sensitive: true,  mem: [30, 15, 7.5, 3.75], lat: [15, 8, 4, 6],      deg: [0, 0.3, 2.8, 9.0], act: [18, 9, 4.5, 2.25] },
  { name: 'Feed-fwd 1',  sensitive: false, mem: [60, 30, 15, 7.5],   lat: [10, 6, 3, 5],      deg: [0, 0.5, 1.5, 4.2], act: [36, 18, 9, 4.5] },
  { name: 'Attention 2', sensitive: true,  mem: [30, 15, 7.5, 3.75], lat: [15, 8, 4, 6],      deg: [0, 0.4, 3.1, 9.5], act: [18, 9, 4.5, 2.25] },
  { name: 'Feed-fwd 2',  sensitive: false, mem: [60, 30, 15, 7.5],   lat: [10, 6, 3, 5],      deg: [0, 0.6, 1.8, 4.8], act: [36, 18, 9, 4.5] },
  { name: 'Output head', sensitive: true,  mem: [20, 10, 5, 2.5],    lat: [3, 1.8, 1, 2],     deg: [0, 0.2, 1.5, 6.0], act: [12, 6, 3, 1.5] },
];
const LIMITS = { mem: 130, sram: 250, sensitiveLevel: 1, jump: 1 };
const EPS = 1e-9;

function solve(maxLatency) {
  let best = null;
  for (let code = 0; code < 4 ** LAYERS.length; code++) {
    const pick = LAYERS.map((_, i) => (code >> (2 * i)) & 3);
    let mem = 0, lat = 0, deg = 0, ok = true;
    for (let i = 0; i < LAYERS.length && ok; i++) {
      const l = LAYERS[i], p = pick[i];
      mem += l.mem[p]; lat += l.lat[p]; deg += l.deg[p];
      if (l.sensitive && p > LIMITS.sensitiveLevel) ok = false;
      if (i > 0) {
        if (Math.abs(p - pick[i - 1]) > LIMITS.jump) ok = false;
        if (LAYERS[i - 1].act[pick[i - 1]] + l.mem[p] + l.act[p] > LIMITS.sram + EPS) ok = false;
      }
    }
    if (!ok || mem > LIMITS.mem + EPS || lat > maxLatency + EPS) continue;
    if (!best || deg < best.deg - EPS) best = { pick, mem, lat, deg };
  }
  return best;
}
