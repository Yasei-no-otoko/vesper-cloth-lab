async function source(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load ${url.pathname} (${response.status})`);
  return response.text();
}

async function kernel(device, module, entryPoint, buffers) {
  const label = 'Vesper ' + entryPoint;
  const pipeline = await device.createComputePipelineAsync({
    label, layout: 'auto', compute: { module, entryPoint },
  });
  const group = device.createBindGroup({
    label, layout: pipeline.getBindGroupLayout(0),
    entries: buffers.flatMap((buffer, binding) => buffer ? [{ binding, resource: { buffer } }] : []),
  });
  return (pass, x, y = 1, z = 1) => {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y, z);
  };
}

// Native grid.glsl, 4 mm voxels. Pack two samples per u32 and round up to
// a 256-byte row alignment. No writable half-float texture feature required.
export async function bakeField(device) {
  const module = device.createShaderModule({
    label: 'Vesper body field', code: await source(new URL('./geometry-field.wgsl', import.meta.url)),
  });
  const size = [224, 480, 120];
  const bytesPerRow = 512;
  const staging = device.createBuffer({
    label: 'Vesper packed field', size: bytesPerRow * size[1] * size[2],
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  try {
    const bake = await kernel(device, module, 'bakeField', [staging]);
    const texture = device.createTexture({
      label: 'Vesper body field', dimension: '3d', size, format: 'r16float',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    });
    const encoder = device.createCommandEncoder({ label: 'Vesper bake' });
    const pass = encoder.beginComputePass({ label: 'Vesper body distance' });
    bake(pass, 1, size[1], size[2]);
    pass.end();
    encoder.copyBufferToTexture({ buffer: staging, bytesPerRow, rowsPerImage: size[1] }, { texture }, size);
    device.queue.submit([encoder.finish()]);
    return texture;
  } finally {
    staging.destroy();
  }
}

export async function createGeometry(device, data, solver) {
  const parts = await Promise.all([
    source(new URL('./geometry-pose.wgsl', import.meta.url)),
    source(new URL('./geometry.wgsl', import.meta.url)),
  ]);
  const module = device.createShaderModule({ label: 'Vesper surfaces', code: parts.join('\n') });
  const { STORAGE, VERTEX, INDEX, COPY_SRC, COPY_DST, UNIFORM } = GPUBufferUsage;
  const vertex = STORAGE | VERTEX | COPY_SRC;

  function upload(label, bytes, usage) {
    const buffer = device.createBuffer({
      label: 'Vesper ' + label, size: bytes.byteLength, usage, mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(bytes);
    buffer.unmap();
    return buffer;
  }
  function output(label, count) {
    return device.createBuffer({ label: 'Vesper ' + label, size: count * 16, usage: vertex });
  }
  function mesh(label, indices, position, normal, attribute = null) {
    const index = upload(label + ' indices', indices, INDEX | COPY_SRC);
    return { position, normal, attribute, index, count: indices.byteLength / 4 };
  }

  const formCount = data.formPositions.byteLength / 16;
  const clothCount = data.surfaceNodes.byteLength / 48;
  const form = mesh('form', data.formIndices,
    output('posed form', formCount), output('posed normals', formCount));
  const cloth = mesh('cloth', data.surfaceIndices,
    output('cloth surface', clothCount), output('cloth normals', clothCount),
    upload('cloth stencils', data.surfaceNodes, vertex));
  // Rail, clip and shirt bar share a local-space mesh. The two clip draws
  // use the same indices. Preserve the material ID in the fourth component.
  const rack = mesh('rack', data.rackIndices,
    upload('rack', data.rackPositions, vertex), upload('rack normals', data.rackNormals, vertex));
  const motion = device.createBuffer({
    label: 'Vesper pose and shirt', size: 32, usage: UNIFORM | COPY_DST,
  });
  const [articulate, subdivide] = await Promise.all([
    kernel(device, module, 'articulate', [
      motion, upload('form rest', data.formPositions, STORAGE),
      upload('form normals', data.formNormals, STORAGE), null, form.position, form.normal,
    ]),
    kernel(device, module, 'subdivide', [
      motion, solver.x, solver.normal, cloth.attribute, cloth.position, cloth.normal,
    ]),
  ]);

  const formGroups = Math.ceil(formCount / 128);
  const clothGroups = Math.ceil(clothCount / 128);
  let swing = NaN, flex = NaN, split = NaN;
  function update(encoder, stepFloats) {
    // As in Studio, rigid body movement only changes the render transform.
    // Step::pose.xy and Step::shirt.y are the only inputs to these kernels.
    const changed = swing !== stepFloats[68] || flex !== stepFloats[69];
    if (changed || split !== stepFloats[73]) {
      device.queue.writeBuffer(motion, 0, stepFloats, 68, 8);
      swing = stepFloats[68];
      flex = stepFloats[69];
      split = stepFloats[73];
    }
    const pass = encoder.beginComputePass({ label: 'Vesper surfaces' });
    if (changed) articulate(pass, formGroups);
    subdivide(pass, clothGroups);
    pass.end();
  }
  return { form, cloth, rack, update };
}
