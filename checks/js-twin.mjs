#!/usr/bin/env node
// Twin check: runs the three.js page's own SIM block (cut out of index.html) and stormsea.py side by side and
// compares them number by number. Usage: node checks/js-twin.mjs [STEPS] [--control]
// Exit 0 match, 1 differ, 2 setup error. --control nudges the page's storm wind by 1e-6 first, so it must exit 1.
import { existsSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const TOL = 1e-9;
const CONTROL = process.argv.includes('--control');
const STEPS = Number(process.argv.slice(2).find((a) => !a.startsWith('--')) || 600);
const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const page = resolve(repo, '../../ThreeJS/ThreeJSWebGPUStormSea/index.html');

if (!existsSync(page)) {
  console.error(`Twin page not found: ${page}\nCheck out ThreeJSWebGPUStormSea at ../../ThreeJS/ThreeJSWebGPUStormSea, relative to this repository.`);
  process.exit(2);
}
const html = readFileSync(page, 'utf8');
const a = html.indexOf('// SIM-START');
const b = html.indexOf('// SIM-END');
if (a < 0 || b < a) {
  console.error(`No // SIM-START ... // SIM-END block in ${page}`);
  process.exit(2);
}
const sim = new Function(`${html.slice(a, b)}
return { SEED, CASCADES, WEATHERS, WEATHER_ORDER, makeXi, weatherAmps, oceanFields, makeBuoy, buoyUpdate, buoyHeight,
  makeShip, shipStep, cameraPose, makeSky, skyStep };`)();

// The same steps as stormsea.py --dump: storm, blend 1, auto camera, 1/30 s.
function dump(steps) {
  const W = sim.WEATHERS.storm;
  const xis = sim.CASCADES.map((c, ci) => sim.makeXi(64, sim.SEED + ci * 7919));
  const amps = sim.weatherAmps(64, W, xis);
  const buoy = sim.makeBuoy(64, xis[0]);
  const ship = sim.makeShip();
  const sky = sim.makeSky(sim.SEED + 1);
  const heightAt = (x, z) => sim.buoyHeight(buoy, x, z);
  let t = 0;
  const dt = 1 / 30;
  const out = [];
  for (let n = 0; n < steps; n++) {
    t += dt;
    sim.buoyUpdate(buoy, amps[0], amps[0], 1, t);
    sim.shipStep(ship, dt, t, heightAt, W);
    const pose = sim.cameraPose('auto', t, ship, heightAt);
    const camYaw = Math.atan2(-(pose.look[2] - pose.pos[2]), pose.look[0] - pose.pos[0]);
    const r = sim.skyStep(sky, t, W, pose.pos[0], pose.pos[2], camYaw);
    const last = sky.strikes[sky.strikes.length - 1];
    out.push({
      t, ship: [ship.x, ship.z, ship.yaw, ship.heave, ship.pitch, ship.roll, ship.spray],
      pos: pose.pos, look: pose.look, shot: pose.shot, flash: r.flash,
      strikes: sky.strikes.length, count: sky.count,
      first: last ? last.path.main[0] : null, last: last ? last.path.main[last.path.main.length - 1] : null,
      forks: last ? last.path.forks.length : null,
    });
  }
  return out;
}

// The same values as stormsea.py --dump-ocean: probes of cascade 0 at t = 3.7, and 4 x std(h) over both cascades.
function hsMeasured(name, t = 3.7) {
  const xis = sim.CASCADES.map((c, ci) => sim.makeXi(64, sim.SEED + ci * 7919));
  const amps = sim.weatherAmps(64, sim.WEATHERS[name], xis);
  let v = 0;
  const per = [];
  sim.CASCADES.forEach((c, ci) => {
    const f = sim.oceanFields(64, c.L, xis[ci], amps[ci], amps[ci], 1, t);
    let mean = 0;
    for (const x of f.h) mean += x;
    mean /= f.h.length;
    let acc = 0;
    for (const x of f.h) acc += (x - mean) * (x - mean);
    v += acc / f.h.length;
    per.push(4 * Math.sqrt(acc / f.h.length));
  });
  return [4 * Math.sqrt(v), per];
}

function dumpOcean() {
  const W = sim.WEATHERS.storm;
  const xis = sim.CASCADES.map((c, ci) => sim.makeXi(64, sim.SEED + ci * 7919));
  const amps = sim.weatherAmps(64, W, xis);
  const f = sim.oceanFields(64, sim.CASCADES[0].L, xis[0], amps[0], amps[0], 1, 3.7);
  const out = [0, 1, 777, 2080, 4095].map((i) => ({ i, h: f.h[i], dx: f.dx[i], sx: f.sx[i], dxx: f.dxx[i] }));
  for (const name of sim.WEATHER_ORDER) {
    const [measured, cascades] = hsMeasured(name);
    out.push({ weather: name, hs: sim.WEATHERS[name].hs, measured, cascades });
  }
  return out;
}

function python(args) {
  const text = execFileSync('python3', ['-B', join(repo, 'stormsea.py'), ...args], { encoding: 'utf8', maxBuffer: 1 << 28 });
  return text.trim().split('\n').map((line) => JSON.parse(line));
}

function compare(name, js, py) {
  const s = { values: 0, bad: 0, maxAbs: 0, maxRel: 0, worst: '', first: '' };
  const walk = (x, y, path) => {
    if (typeof x === 'number' && typeof y === 'number') {
      s.values++;
      const d = Math.abs(x - y);
      const rel = d === 0 ? 0 : d / Math.max(Math.abs(x), Math.abs(y));
      if (d > s.maxAbs) { s.maxAbs = d; s.worst = path; }
      s.maxRel = Math.max(s.maxRel, rel);
      if (d > TOL && rel > TOL && !s.bad++) s.first = `${path}: js ${x} python ${y}`;
    } else if (Array.isArray(x) && Array.isArray(y) && x.length === y.length) {
      x.forEach((v, i) => walk(v, y[i], `${path}[${i}]`));
    } else if (x && y && typeof x === 'object' && typeof y === 'object' && !Array.isArray(x) && !Array.isArray(y)) {
      const keys = new Set([...Object.keys(x), ...Object.keys(y)]);
      for (const k of keys) walk(x[k], y[k], `${path}.${k}`);
    } else {
      s.values++;
      if (x !== y && !s.bad++) s.first = `${path}: js ${JSON.stringify(x)} python ${JSON.stringify(y)}`;
    }
  };
  if (js.length !== py.length) {
    s.bad++;
    s.first = `line count: js ${js.length} python ${py.length}`;
  } else {
    js.forEach((row, i) => walk(row, py[i], `line ${i + 1}`));
  }
  console.log(`${s.bad ? 'FAIL' : 'PASS'}  ${name}: ${js.length} lines, ${s.values} values, ${s.bad} beyond ${TOL}, ` +
    `max abs diff ${s.maxAbs.toExponential(3)}${s.worst ? ` (${s.worst})` : ''}, max rel diff ${s.maxRel.toExponential(3)}`);
  if (s.bad) console.log(`      first difference: ${s.first}`);
  return s.bad === 0;
}

console.log(`page: ${page}`);
if (CONTROL) {
  sim.WEATHERS.storm.wind += 1e-6;
  console.log('control run: the page\'s storm wind is nudged by 1e-6, the comparison must fail');
}
const ok1 = compare(`--dump ${STEPS}`, dump(STEPS), python(['--dump', String(STEPS)]));
const ok2 = compare('--dump-ocean', dumpOcean(), python(['--dump-ocean']));
process.exit(ok1 && ok2 ? 0 : 1);
