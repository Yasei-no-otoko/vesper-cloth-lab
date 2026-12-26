// WebAssembly owns the 180 Hz controller and triangle picker. The JS bridge
// copies the static mesh once and only uploads current positions on a pick.
const actions = new Map(['shirt', 'travel', 'cycle', 'wind', 'motion', 'toggle'].map((s, i) => [s, i]));
const stepFloats = 84, stepLimit = 8;

async function loadModule() {
  const url = new URL('../assets/rig.wasm', import.meta.url);
  if (url.protocol === 'file:' && globalThis.process?.versions?.node) {
    const { readFile } = await import('node:fs/promises');
    return readFile(url);
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error('Cannot load rig.wasm (' + response.status + ')');
  return response.arrayBuffer();
}

function xyz(p) {
  if (!(p?.length >= 3) || ![p[0], p[1], p[2]].every(x => Number.isFinite(x) && Number.isFinite(Math.fround(x)))) {
    throw new TypeError('Expected a finite three-dimensional coordinate');
  }
}

export async function createRig(data) {
  const { seed, indices, formPositions, formIndices, boxerVertices } = data;
  for (const [array, stride] of [[seed, 16], [indices, 12], [formPositions, 16], [formIndices, 12]]) {
    if (!(array instanceof Uint8Array) || array.byteLength % stride) {
      throw new TypeError('Expected packed float4 positions and uint32 triangles');
    }
  }
  const count = seed.byteLength / 16;
  if (!Number.isInteger(boxerVertices) || boxerVertices < 0 || boxerVertices > count ||
      (data.nodes && data.nodes.byteLength !== count * 48)) {
    throw new RangeError('Invalid garment split or node count');
  }
  const { instance } = await WebAssembly.instantiate(await loadModule());
  const rig = instance.exports;
  let end = rig.__heap_base.value;
  function reserve(bytes) {
    const offset = end;
    end += Math.ceil(bytes / 16) * 16;
    return offset;
  }
  // Fabric::seed is the packed rest field of Fabric::nodes.
  const inputs = [seed, indices, formPositions, formIndices];
  const offsets = inputs.map(array => reserve(array.byteLength));
  const current = reserve(seed.byteLength);
  const posed = reserve(formPositions.byteLength);
  const pickStep = reserve(stepFloats * 4);
  const extra = end - rig.memory.buffer.byteLength;
  if (extra > 0) rig.memory.grow(Math.ceil(extra / 65536));
  const memory = rig.memory.buffer;
  const bytes = new Uint8Array(memory);
  inputs.forEach((array, i) => bytes.set(array, offsets[i]));
  if (!rig.init(offsets[0], count, boxerVertices, offsets[1], indices.byteLength / 4,
                offsets[2], formPositions.byteLength / 16, offsets[3], formIndices.byteLength / 4, posed)) {
    throw new RangeError('Invalid cloth or mannequin geometry');
  }
  rig.reset();
  const state = new Float32Array(memory, rig.state(), 12);
  const positions = new Float32Array(memory, current, count * 4);
  const retained = new Float32Array(memory, pickStep, stepFloats);
  const batches = [];
  return {
    // This view remains valid until the next tick. Copy any retained frames.
    tick(n) {
      if (!Number.isInteger(n) || n < 1 || n > stepLimit) throw new RangeError('Expected 1 to 8 steps');
      const pointer = rig.tick(n);
      return batches[n] ??= new Float32Array(memory, pointer, n * stepFloats);
    },
    state() {
      rig.state();
      return {
        time: state[0], travel: state[1], target: state[2], shirtTravel: state[3], shirtTarget: state[4],
        shirt: !!state[5], shirtWaiting: !!state[6], boxersWaiting: !!state[7], wind: !!state[8],
        motion: !!state[9], dragging: !!state[10], cycling: !!state[11],
      };
    },
    command(action, value) {
      if (!actions.has(action)) throw new RangeError('Unknown rig command ' + action);
      if (action === 'travel' && !Number.isFinite(value)) throw new TypeError('Expected a travel fraction');
      rig.command(actions.get(action), action === 'travel' ? value : +!!value);
    },
    pick(snapshot, origin, direction, step = null) {
      if (!(snapshot instanceof Float32Array) || snapshot.length !== positions.length) {
        throw new RangeError('Expected one deformed float4 per particle');
      }
      xyz(origin);
      xyz(direction);
      if (step != null) {
        if (!(step instanceof Float32Array) || step.length !== stepFloats) {
          throw new RangeError('Expected the 84 floats of the matching simulation step');
        }
        retained.set(step);
      }
      positions.set(snapshot);
      const pointer = rig.pick(current, origin[0], origin[1], origin[2],
                               direction[0], direction[1], direction[2], step == null ? 0 : pickStep);
      if (!pointer) return null;
      const hit = new Float32Array(memory, pointer, 9);
      return { rest: [hit[0], hit[1], hit[2]], world: [hit[3], hit[4], hit[5]],
        shirt: !!hit[6], index: hit[7], dist: hit[8] };
    },
    grasp(rest, world, isShirt) {
      xyz(rest);
      xyz(world);
      rig.grasp(rest[0], rest[1], rest[2], world[0], world[1], world[2], +!!isShirt);
    },
    pull(world) {
      xyz(world);
      rig.pull(world[0], world[1], world[2]);
    },
    release() { rig.release(); },
    reset() { rig.reset(); },
  };
}
