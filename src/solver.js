import { createContact } from './contact.js';

const stepBytes = 336;
const stepLimit = 8;
const iterations = 3;

async function source(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load ${url.pathname} (${response.status})`);
  return response.text();
}

// A dispatch record replaces the native push constants. Keep its offset fixed
// per (substep, colour) so all dispatches can share one immutable buffer.
function makeSchedule(device, bytes, particles) {
  const colors = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const groups = bytes.byteLength / 8;
  const stride = Math.max(16, device.limits.minUniformBufferOffsetAlignment);
  const slots = groups + 1;
  const buffer = device.createBuffer({
    label: 'Vesper solver ranges',
    size: stride * slots * stepLimit,
    usage: GPUBufferUsage.UNIFORM,
    mappedAtCreation: true,
  });
  const words = new Uint32Array(buffer.getMappedRange());
  const counts = [];
  for (let slot = 0; slot < slots; ++slot) {
    const start = slot ? colors.getUint32((slot - 1) * 8, true) : 0;
    const count = slot ? colors.getUint32((slot - 1) * 8 + 4, true) : particles;
    counts.push(Math.ceil(count / (slot ? 64 : 128)));
    for (let t = 0; t < stepLimit; ++t) {
      words.set([start, count, t, 0], (t * slots + slot) * stride / 4);
    }
  }
  buffer.unmap();
  return { buffer, stride, slots, counts };
}

export async function createSolver(device, data, field) {
  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST } = GPUBufferUsage;
  const particles = data.seed.byteLength / 16;
  const schedule = makeSchedule(device, data.colors, particles);
  const shader = Promise.all([
    source(new URL('./geometry-pose.wgsl', import.meta.url)),
    source(new URL('./solver.wgsl', import.meta.url)),
  ]);

  function array(label, bytes, usage = STORAGE) {
    const buffer = device.createBuffer({
      label: 'Vesper ' + label, size: bytes.byteLength, usage, mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(bytes);
    buffer.unmap();
    return buffer;
  }
  function state(label, extra = 0) {
    return device.createBuffer({
      label: 'Vesper ' + label, size: data.seed.byteLength, usage: STORAGE | extra,
    });
  }
  const seed = array('initial positions', data.seed, COPY_SRC);
  const x = state('positions', COPY_DST | COPY_SRC);
  const old = state('previous positions');
  const v = state('velocities', COPY_DST);
  const normal = state('normals and strain');
  const velocityOffset = state('carrier velocities');
  const steps = device.createBuffer({
    label: 'Vesper simulation steps', size: stepLimit * stepBytes, usage: UNIFORM | COPY_DST,
  });
  const resources = [
    steps, x, old, v, state('inertial targets'), array('nodes', data.nodes),
    array('face incidences', data.faces), array('hinges', data.hinges),
    array('vertex order', data.order), normal, field.createView(),
    device.createSampler({
      label: 'Vesper body field', minFilter: 'linear', magFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
    }),
    array('open pattern', data.threading), velocityOffset,
  ];

  // Each entry point references at most eight storage buffers. Separate
  // reflected layouts also allow the normals pass to run without a Step.
  async function kernel(entryPoint, bindings) {
    const module = await modulePromise;
    const pipeline = await device.createComputePipelineAsync({
      label: 'Vesper ' + entryPoint, layout: 'auto', compute: { module, entryPoint },
    });
    const fixed = device.createBindGroup({
      label: 'Vesper ' + entryPoint, layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map(binding => ({
        binding, resource: binding === 10 || binding === 11
          ? resources[binding] : { buffer: resources[binding] },
      })),
    });
    const ranges = [];
    if (entryPoint !== 'fabricNormals') {
      const layout = pipeline.getBindGroupLayout(1);
      for (let t = 0; t < stepLimit; ++t) {
        const row = [];
        const n = entryPoint === 'minimize' ? schedule.slots : 1;
        for (let slot = 0; slot < n; ++slot) {
          const offset = (t * schedule.slots + slot) * schedule.stride;
          row.push(device.createBindGroup({
            layout, entries: [{ binding: 0, resource: { buffer: schedule.buffer, offset, size: 16 } }],
          }));
        }
        ranges.push(row);
      }
    }
    return {
      bind(pass) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, fixed);
      },
      dispatch(pass, t, slot = 0) {
        if (ranges.length) pass.setBindGroup(1, ranges[t][slot]);
        pass.dispatchWorkgroups(schedule.counts[slot]);
      },
    };
  }

  const modulePromise = shader.then(parts => device.createShaderModule({
    label: 'Vesper cloth solver', code: parts.join('\n'),
  }));
  const [predict, minimize, velocity, normals, contact] = await Promise.all([
    kernel('predict',       [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 13]),
    kernel('minimize',      [0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12]),
    kernel('velocityStep',  [0, 1, 2, 3, 4]),
    kernel('fabricNormals', [1, 5, 6, 9]),
    createContact(device, data, { x, old, v, velocityOffset }),
  ]);

  function computeNormals(pass) {
    normals.bind(pass);
    normals.dispatch(pass, 0);
  }
  function advance(encoder, stepFloats, count, reset) {
    if (!Number.isInteger(count) || count < 0 || count > stepLimit ||
        (count && stepFloats.byteLength < count * stepBytes)) {
      throw new RangeError('Invalid Vesper solver step count or payload');
    }
    if (!count && !reset) return;
    if (reset) {
      encoder.copyBufferToBuffer(seed, 0, x, 0, data.seed.byteLength);
      encoder.clearBuffer(v);
    }
    if (count) device.queue.writeBuffer(steps, 0, stepFloats, 0, count * stepBytes / 4);
    const pass = encoder.beginComputePass({ label: 'Vesper cloth dynamics' });
    if (reset) computeNormals(pass);
    for (let t = 0; t < count; ++t) {
      predict.bind(pass);
      predict.dispatch(pass, t);
      minimize.bind(pass);
      // Separate dispatches supply storage ordering between colour classes.
      // Each class contains only independent vertices, including hinge links.
      for (let iter = 0; iter < iterations; ++iter) {
        for (let k = 1; k < schedule.slots; ++k) {
          minimize.dispatch(pass, t, iter % 2 ? schedule.slots - k : k);
        }
      }
      contact.record(pass);
      velocity.bind(pass);
      velocity.dispatch(pass, t);
      contact.friction(pass);
      computeNormals(pass);
    }
    pass.end();
  }
  return { x, old, v, normal, velocityOffset, steps, advance, contact };
}
