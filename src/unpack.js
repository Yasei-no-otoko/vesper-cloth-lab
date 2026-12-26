// Inverse of tools/compact.py. All values are IEEE bit patterns or indices
// until a float32 prediction is explicitly needed. Preserve the original
// directory, its absolute offsets and zero padding for the GPU upload path.
export async function unpack(response) {
  if (!response.ok || !response.body) throw new Error(`Cannot load cloth data (${response.status})`);
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
  const packed = new Uint8Array(await new Response(stream).arrayBuffer());
  return restore(packed);
}

function restore(packed) {
  const view = new DataView(packed.buffer);
  const version = view.getUint32(0, false);
  const compact = version === 0x56435a32; // VCZ2 adds narrow lanes and mirrored scanlines.
  if (!compact && version !== 0x56435a31) throw new Error('Unknown cloth data version');
  const length = view.getUint32(4, true);
  const directory = JSON.parse(new TextDecoder().decode(packed.subarray(8, 8 + length)));
  const start = directory.seed[0];
  const size = directory.rackIndices[0] + directory.rackIndices[1];
  if (start < 4 + length || size > 128 * 1024 * 1024) throw new Error('Invalid cloth directory');
  const output = new ArrayBuffer(size);
  new Uint8Array(output, 0, start).set(packed.subarray(4, start + 4));
  const words = name => {
    const [offset, bytes] = directory[name];
    return new Uint32Array(output, offset, bytes / 4);
  };
  let cursor = start + 4;

  function read(dst, width, delta = true) {
    cursor = unplane(packed, cursor, dst, width, delta, compact);
    return dst;
  }
  const nodes = read(words('nodes'), 12);
  read(words('order'), 1);
  read(words('colors'), 2);
  read(words('threading'), 4);
  const indices = read(words('indices'), 3);
  read(words('surfaceIndices'), 12);
  read(words('rackPositions'), 4);
  read(words('rackNormals'), 4);
  read(words('rackIndices'), 6);

  const faceAt = new Uint32Array(nodes.length / 12);
  const hingeAt = new Uint32Array(faceAt.length);
  restoreNodes(words('seed'), nodes, faceAt, hingeAt);
  restoreFaces(read, words('faces'), indices, faceAt);
  restoreHinges(read, words('hinges'), hingeAt);
  restoreSurface(read, words('surfaceNodes'), nodes);
  let rows;
  if (compact) {
    const count = view.getUint32(cursor, true);
    rows = new Uint8Array(packed.buffer, cursor + 4, count);
    cursor += 4 + count;
  }
  restoreForm(read, words, rows);
  if (cursor !== packed.length) throw new Error('Unexpected cloth payload length');
  return output;
}

// Transpose byte planes back into strided little-endian fields. Prefix
// sums wrap modulo 2^32, including the sign bit of floating-point data.
function unplane(packed, cursor, dst, width, delta, compact) {
  const count = dst.length / width;
  if (!Number.isInteger(count)) throw new Error('Invalid cloth section');
  for (let field = 0; field < width; ++field) {
    const bytes = compact ? packed[cursor++] : 4;
    if (cursor + bytes * count > packed.length) throw new Error('Truncated cloth data');
    let value = 0;
    if (bytes === 1) {
      for (let i = field; i < dst.length; i += width) {
        const v = packed[cursor++] << 24 >> 24;
        dst[i] = value = delta ? (value + v) | 0 : v;
      }
    } else if (bytes === 2) {
      for (let i = field; i < dst.length; i += width, ++cursor) {
        const v = (packed[cursor] | packed[cursor + count] << 8) << 16 >> 16;
        dst[i] = value = delta ? (value + v) | 0 : v;
      }
      cursor += count;
    } else if (bytes === 4) {
      for (let i = field; i < dst.length; i += width, ++cursor) {
        const v = packed[cursor] | packed[cursor + count] << 8 |
                  packed[cursor + 2 * count] << 16 | packed[cursor + 3 * count] << 24;
        dst[i] = value = delta ? (value + v) | 0 : v;
      }
      cursor += 3 * count;
    } else throw new Error('Invalid cloth lane width');
  }
  return cursor;
}

function restoreNodes(seed, nodes, faceAt, hingeAt) {
  for (let i = 0; i < faceAt.length; ++i) {
    for (let j = 0; j < 4; ++j) seed[4*i+j] = nodes[12*i+j];
    faceAt[i] = nodes[12*i+8];
    hingeAt[i] = nodes[12*i+10];
  }
}

function restoreFaces(read, faces, indices, faceAt) {
  // Each triangle contributes three adjacent-vertex records. After rotating
  // the UV basis, apply the signed correction to its exact float32 bits.
  const uv = new Float32Array(faces.buffer, faces.byteOffset, faces.length);
  const tri = read(new Uint32Array(indices.length / 3 * 10), 10);
  const diff = read(new Uint32Array(indices.length / 3 * 8), 8, false);
  for (let i = 0; i < diff.length; ++i) diff[i] = (diff[i] >>> 1) ^ -(diff[i] & 1);
  for (let i = 0, t = 0, e = 0; i < indices.length; i += 3, t += 10, e += 8) {
    const x = indices[i], y = indices[i+1], z = indices[i+2];
    const a = 12 * faceAt[x]++, b = 12 * faceAt[y]++, c = 12 * faceAt[z]++;
    faces[a] = y; faces[a+1] = z;
    faces[b] = z; faces[b+1] = x;
    faces[c] = x; faces[c+1] = y;
    faces[a+2] = faces[b+2] = faces[c+2] = tri[t];
    faces[a+3] = faces[b+3] = faces[c+3] = tri[t+1];
    faces[a+8] = faces[b+8] = faces[c+8] = tri[t+2];
    faces[a+9] = faces[b+10] = tri[t+3];
    faces[b+9] = faces[c+10] = tri[t+4];
    faces[c+9] = faces[a+10] = tri[t+5];
    for (let k = 4; k <= 6; k += 2) {
      const j = e + (k - 4) * 2;
      faces[a+k] = tri[t+k+2];
      faces[a+k+1] = tri[t+k+3];
      faces[b+k] = faces[a+k+1] + diff[j];
      uv[b+k+1] = -(uv[a+k] + uv[a+k+1]);
      faces[b+k+1] += diff[j+1];
      faces[c+k] = faces[b+k+1] + diff[j+2];
      faces[c+k+1] = faces[a+k] + diff[j+3];
    }
  }
}

function restoreHinges(read, hinges, hingeAt) {
  // Expand the hinge into each owner's adjacency list, swapping its ID
  // and bending weight into lane zero as in Fabric's native constructor.
  const unique = read(new Uint32Array(hinges.length / 4), 8);
  for (let i = 0; i < unique.length; i += 8) {
    for (let k = 0; k < 4; ++k) {
      const base = 8 * hingeAt[unique[i+k]]++;
      for (let j = 0; j < 8; ++j) hinges[base+j] = unique[i+j];
      hinges[base] = unique[i+k]; hinges[base+k] = unique[i];
      hinges[base+4] = unique[i+k+4]; hinges[base+k+4] = unique[i+4];
    }
  }
}

function restoreSurface(read, surface, nodes) {
  const links = read(new Uint32Array(surface.length / 3), 4);
  const source = new Float32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  const attrib = new Float32Array(surface.buffer, surface.byteOffset, surface.length);
  for (let i = 0, s = 0; i < links.length; i += 4, s += 12) {
    const a = 12 * links[i], b = 12 * links[i+1];
    if (a === b) {
      for (let j = 0; j < 8; ++j) surface[s+j] = nodes[a+j];
    } else {
      for (let j = 0; j < 8; ++j) attrib[s+j] = 0.5 * Math.fround(source[a+j] + source[b+j]);
    }
    for (let j = 0; j < 4; ++j) surface[s+j+8] = links[i+j];
  }
}

function restoreForm(read, words, rows) {
  for (const name of ['formPositions', 'formNormals']) {
    const dst = words(name);
    const xyz = read(new Uint32Array(dst.length / (rows ? 8 : 4) * 3), 3);
    if (!rows) {
      for (let i = 0, t = 0; i < xyz.length; i += 3, t += 4) {
        dst[t] = xyz[i]; dst[t+1] = xyz[i+1]; dst[t+2] = xyz[i+2];
        if (name === 'formPositions') dst[t+3] = xyz[i+2];
      }
      continue;
    }
    // Each half scanline predicts the other in reverse order. Flip the X
    // sign and undo the exact integer corrections from the original mesh.
    const diff = read(new Uint32Array(xyz.length), 3, false);
    let i = 0, next = 0;
    for (const half of rows) {
      let left = next, right = next + 8*half - 4;
      next += 8 * half;
      for (; left < right; left += 4, right -= 4) {
        for (let k = 0; k < 3; ++k, ++i) {
          const v = xyz[i], d = diff[i];
          dst[left+k] = v;
          dst[right+k] = (k ? v : v ^ 0x80000000) + ((d >>> 1) ^ -(d & 1));
        }
        if (name === 'formPositions') {
          dst[left+3] = dst[left+2];
          dst[right+3] = dst[right+2];
        }
      }
    }
    if (next !== dst.length) throw new Error('Incomplete mannequin scanlines');
  }
  const form = words('formIndices');
  const quads = read(new Uint32Array(form.length / 6 * 4), 4, false);
  for (let i = 0, j = 0, a = 0; i < quads.length; i += 4, j += 6) {
    a += quads[i] >>> 1;
    const b = a - quads[i+1], c = a - quads[i+2], d = a - quads[i+3];
    form[j] = a; form[j+1] = b;
    form[j+2] = quads[i] & 1 ? c : d;
    form[j+3] = quads[i] & 1 ? a : b;
    form[j+4] = c; form[j+5] = d;
  }
}
