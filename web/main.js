// SPDX-License-Identifier: Apache-2.0
// Steps the exported organ-probe solver (model/organ.onnx) with onnxruntime-web and draws it
// with three.js. One session.run is one implicit time step with all learned iterations.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const MODEL = params.get("model") || "model";
const STEPS_PER_FRAME = Number(params.get("steps") || 2); // 2 x 1/120 s = real time at 60 fps
const MAX_PROBE_MOVE = 0.0005; // m per step: keeps the probe's motion inside the contact bound

const meta = await (await fetch(`${MODEL}/organ.json`)).json();
const n = meta.vertices;
const o = meta.obstacles.length;
const probe = meta.probe;

// ---------------------------------------------------------------- runtime
const wanted = params.get("ep") || "webgpu";
let session;
let ep = wanted;
try {
  session = await ort.InferenceSession.create(`${MODEL}/organ.onnx`, {
    executionProviders: [wanted],
    graphOptimizationLevel: "all",
  });
} catch (err) {
  console.warn(`${wanted} failed, using wasm`, err);
  ep = "wasm";
  session = await ort.InferenceSession.create(`${MODEL}/organ.onnx`, { executionProviders: ["wasm"] });
}
$("ep").textContent = ep === "webgpu" ? "WebGPU" : ep;
$("mesh").textContent = `${n} vertices, ${meta.tetrahedra} tets, ${meta.iterations} it.`;

// ---------------------------------------------------------------- state
let x, v, hg, hu, logScale, t, k, offset, offsetPrev;
function reset() {
  x = Float32Array.from(meta.rest);
  v = new Float32Array(3 * n);
  hg = new Float32Array(3 * n);
  hu = new Float32Array(3 * n);
  logScale = Float32Array.of(meta.initial_log_scale);
  offset = new Float32Array(3 * o);
  offsetPrev = new Float32Array(3 * o);
  t = 0;
  k = 0;
}
reset();

const path = probe.path; // offsets of the probe per step: press, sweep
const cycle = [...path, ...path.slice().reverse()];
let mouseTarget = null; // [dx, dy, dz] when the mouse drives the probe

function nextProbeOffset() {
  const i = probe.index * 3;
  const cur = [offset[i], offset[i + 1], offset[i + 2]];
  const goal = mouseTarget ?? cycle[k % cycle.length];
  const d = goal.map((g, j) => g - cur[j]);
  const len = Math.hypot(...d);
  const s = len > MAX_PROBE_MOVE ? MAX_PROBE_MOVE / len : 1;
  return cur.map((c, j) => c + s * d[j]);
}

const tensor = (data, dims) => new ort.Tensor("float32", data, dims);
async function step() {
  offsetPrev.set(offset);
  offset.set(nextProbeOffset(), probe.index * 3);
  const out = await session.run({
    x: tensor(x, [n, 3]),
    v: tensor(v, [n, 3]),
    history_gradient: tensor(hg, [n, 3]),
    history_update: tensor(hu, [n, 3]),
    log_scale: tensor(logScale, [1]),
    offsets: tensor(offset.slice(), [o, 3]),
    offsets_prev: tensor(offsetPrev.slice(), [o, 3]),
  });
  x = out.x_next.data;
  v = out.v_next.data;
  hg = out.history_gradient_next.data;
  hu = out.history_update_next.data;
  logScale = out.log_scale_next.data;
  t += meta.dt;
  k += 1;
  return {
    ratio: out.residual.data[0] / Math.max(out.residual0.data[0], 1e-30),
    dist: out.min_distance.data[0],
  };
}

// ---------------------------------------------------------------- scene
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
view.appendChild(renderer.domElement);
const scene3 = new THREE.Scene();
scene3.background = new THREE.Color(0x101418);
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.001, 10);
camera.position.set(0.12, 0.1, 0.16);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.015, 0);
controls.update();
scene3.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(0.2, 0.4, 0.3);
scene3.add(sun);

const world = new THREE.Group(); // simulation is z-up, three.js is y-up
world.rotation.x = -Math.PI / 2;
scene3.add(world);

const geometry = new THREE.BufferGeometry();
const positions = new THREE.BufferAttribute(new Float32Array(3 * n), 3);
geometry.setAttribute("position", positions);
geometry.setIndex(meta.surface);
const organ = new THREE.Mesh(
  geometry,
  new THREE.MeshStandardMaterial({ color: 0xb5524a, roughness: 0.55, metalness: 0.0 }),
);
world.add(organ);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(0.3, 0.3),
  new THREE.MeshStandardMaterial({ color: 0x2a3138, roughness: 0.9 }),
);
floor.position.z = -0.001;
world.add(floor);

const a = new THREE.Vector3(...probe.a);
const b = new THREE.Vector3(...probe.b);
const axis = b.clone().sub(a);
const capsule = new THREE.Mesh(
  new THREE.CapsuleGeometry(probe.radius, axis.length(), 8, 24),
  new THREE.MeshStandardMaterial({ color: 0xc8ced4, roughness: 0.3, metalness: 0.8 }),
);
capsule.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis.clone().normalize());
const probeRest = a.clone().add(b).multiplyScalar(0.5);
world.add(capsule);

function draw() {
  positions.array.set(x);
  positions.needsUpdate = true;
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  const i = probe.index * 3;
  capsule.position.set(probeRest.x + offset[i], probeRest.y + offset[i + 1], probeRest.z + offset[i + 2]);
  renderer.render(scene3, camera);
}

// ---------------------------------------------------------------- mouse
const raycaster = new THREE.Raycaster();
let depth = 0.008;
let dragging = false;
function aim(event) {
  if (!$("mouse").checked) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1,
  );
  raycaster.setFromCamera(p, camera);
  const top = new THREE.Plane(new THREE.Vector3(0, 1, 0), -probeRest.z); // world y = sim z
  const hit = new THREE.Vector3();
  if (!raycaster.ray.intersectPlane(top, hit)) return;
  // three.js (x, y, z) -> simulation (x, -z, y)
  mouseTarget = [hit.x - probeRest.x, -hit.z - probeRest.y, -depth];
}
renderer.domElement.addEventListener("pointerdown", (e) => { dragging = $("mouse").checked; aim(e); });
renderer.domElement.addEventListener("pointermove", (e) => dragging && aim(e));
addEventListener("pointerup", () => { dragging = false; });
renderer.domElement.addEventListener("wheel", (e) => {
  if (!$("mouse").checked || !mouseTarget) return;
  depth = Math.min(0.02, Math.max(0, depth + Math.sign(e.deltaY) * 0.001));
  mouseTarget[2] = -depth;
});
$("mouse").addEventListener("change", (e) => {
  controls.enabled = !e.target.checked;
  if (!e.target.checked) mouseTarget = null;
});
$("reset").addEventListener("click", () => { reset(); mouseTarget = null; });
addEventListener("resize", () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ---------------------------------------------------------------- loop
const stepTimes = [];
let frames = 0;
let windowStart = performance.now();
let last = { ratio: NaN, dist: NaN };
let minDist = Infinity;
window.demoStats = { frames: 0, steps: 0, stepMs: [], fps: [], minDistance: Infinity, ep };

async function frame() {
  for (let s = 0; s < STEPS_PER_FRAME; s++) {
    const t0 = performance.now();
    last = await step();
    const ms = performance.now() - t0;
    stepTimes.push(ms);
    if (stepTimes.length > 240) stepTimes.shift();
    window.demoStats.stepMs.push(ms);
    window.demoStats.steps += 1;
    minDist = Math.min(minDist, last.dist);
  }
  draw();
  frames += 1;
  window.demoStats.frames += 1;
  window.demoStats.minDistance = minDist;
  const now = performance.now();
  if (now - windowStart >= 1000) {
    const fps = (frames * 1000) / (now - windowStart);
    window.demoStats.fps.push(fps);
    const sorted = stepTimes.slice().sort((p, q) => p - q);
    $("fps").textContent = fps.toFixed(1);
    $("ms").textContent = `${sorted[Math.floor(sorted.length / 2)].toFixed(2)} ms`;
    $("ratio").textContent = last.ratio.toFixed(3);
    const d = $("dist");
    d.textContent = `${(1000 * minDist).toFixed(3)} mm`;
    d.className = minDist > 0 ? "ok" : "bad";
    $("time").textContent = `${t.toFixed(2)} s`;
    frames = 0;
    windowStart = now;
  }
  requestAnimationFrame(frame);
}
// ?bench=N: time N steps back to back (no drawing), then start the animation.
// The result is in window.demoBench and in the status line.
async function bench(count) {
  for (let i = 0; i < 5; i++) await step(); // warm-up: shader compilation, uploads
  reset();
  const times = [];
  let dmin = Infinity;
  const t0 = performance.now();
  for (let i = 0; i < count; i++) {
    const s0 = performance.now();
    const r = await step();
    times.push(performance.now() - s0);
    dmin = Math.min(dmin, r.dist);
  }
  const total = performance.now() - t0;
  times.sort((p, q) => p - q);
  const q = (f) => times[Math.min(times.length - 1, Math.floor(f * times.length))];
  window.demoBench = {
    ep, steps: count, median_ms: q(0.5), p90_ms: q(0.9), max_ms: times[times.length - 1],
    steps_per_s: (1000 * count) / total, min_distance_m: dmin, simulated_s: t,
  };
  $("status").textContent =
    `Benchmark: ${count} steps, median ${q(0.5).toFixed(2)} ms, p90 ${q(0.9).toFixed(2)} ms, ` +
    `${((1000 * count) / total).toFixed(1)} steps/s, smallest distance ${(1000 * dmin).toFixed(3)} mm.`;
  reset();
}
const benchSteps = Number(params.get("bench") || 0);
if (benchSteps > 0) await bench(benchSteps);
else
  $("status").textContent =
    "The probe presses and sweeps in a loop. Smallest contact distance is over all steps; above zero means no vertex or surface sample entered the probe or the floor.";
requestAnimationFrame(frame);
