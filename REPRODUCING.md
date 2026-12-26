# Reproducing Cloth Lab

The Web app includes a ready-to-run WebAssembly binary. To run it, follow the [two-command setup](README.md#run-locally). To recreate the binary and check the package, use the steps below from the repository root.

## Build the controller

The reference build used Windows x64, Swift 6.2.1 for Windows with Clang and LLD 19.1.5, Python 3.12.10 and Node.js 26.12.1. Node is only needed for the optional offline check. No package installation, inference service or GPU SDK is needed to stage the app.

With the Swift toolchain on your path, run these PowerShell commands.

```powershell
clang++ --version
wasm-ld --version
& ./tools/build-rig.ps1
Get-FileHash -Algorithm SHA256 -LiteralPath ./assets/rig.wasm
python -B tools/stage.py
```

The script looks for Swift's `clang++.exe`. Pass `-Clang` with the full path if needed. Make sure the matching `wasm-ld.exe` is on the path. The compiler supplies `wasm_simd128.h`. No libc or host imports are required.

The equivalent compiler invocation for a toolchain with the WebAssembly target is below. The Windows script is the reference build. Different toolchain versions may emit different bytes.

```sh
clang++ --target=wasm32 -std=c++20 -nostdlib -msimd128 -mbulk-memory -O3 \
  -ffp-contract=off -fno-exceptions -fno-rtti -Wall -Wextra -Werror \
  -Wl,--no-entry,--export-memory,--export=__heap_base,--strip-all \
  src/rig.cpp -o assets/rig.wasm
```

## Check the output

| Input or output | Bytes | SHA-256 |
| --- | ---: | --- |
| `assets/rig.wasm` | 14,770 | `e0cb91f640cbeba7ffec5a3977617726297f17a5de68fedd743763a43994cc00` |
| `assets/atelier.vcz` | 2,397,661 | `f2787d489f8aeb6e2ec8944c1e66fad9fe6eee32d634836c8a43e5afa2467e27` |
| Unpacked scene in memory | 19,849,024 | `e8010278b4e4a171c4c60e34b84c118c76faa933f4106a7060a8e698b3426289` |
| Local `dist` tree, 32 files | 12,731,588 | `74e88cb58836641c82af575e0785d3bb851438f8328d0629f97d35cc906a97f7` |

The staging script prints `tree_sha256`. It hashes each relative path in sorted order, followed by a zero byte and the raw SHA-256 of that file. Passing `--origin` with an HTTPS site root adds canonical and sharing metadata to the HTML, which changes the tree hash. Serve the contents of `dist` as static files. Preserve the raw gzip stream in `atelier.vcz` and omit the HTTP `Content-Encoding` header for that file. The decoder decompresses the archive itself.

The scene archive is a fixed input. It includes the mannequin, two patterns, hangers, material attributes and precomputed mesh relationships. The Web build reproduces the controller and the distributed application. It does not regenerate the source patterns or the studio recording.

## Exercise the rig offline

Save the following example as `check.mjs` alongside `index.html` and run `node check.mjs`. It uses the production decoder and JavaScript bridge. The test advances the guide for 25 simulated seconds and checks that the shirt reaches the hanger and comes back. It runs without a browser or GPU.

```js
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { unpack } from './src/unpack.js'
import { createRig } from './src/rig.js'

const bytes = await unpack(new Response(readFileSync('assets/atelier.vcz')))
const hash = createHash('sha256').update(new Uint8Array(bytes)).digest('hex')
assert.equal(hash, 'e8010278b4e4a171c4c60e34b84c118c76faa933f4106a7060a8e698b3426289')
const length = new DataView(bytes).getUint32(0, true)
const directory = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)))
const data = {boxerVertices: 6671}
for (const [name, [start, size]] of Object.entries(directory)) {
  data[name] = new Uint8Array(bytes, start, size)
}
const rig = await createRig(data)
rig.command('cycle', true)
let reachedHanger = false
for (let frame = 0; frame < 1500; ++frame) {
  const batch = rig.tick(3)
  assert.equal(batch.length, 3 * 84)
  assert.ok(batch.every(Number.isFinite))
  reachedHanger ||= rig.state().shirtTravel === 1
}
assert.ok(reachedHanger)
assert.equal(rig.state().shirtTravel, 0)
assert.equal(rig.state().time, 25)
console.log('Sleeve cycle passed')
```

## Verify the live session

1. Start the local server and open [the sleeve demo](http://127.0.0.1:8080/?demo=sleeves). Confirm that the HUD says **WebGPU**, the cuffs pass both hands and the shirt returns from the hanger. Toggle **W**, **M** and **S**. Press **R** to reset.
2. Open [the recording](http://127.0.0.1:8080/?preview=1). Check that the **Sleeves** chapter starts at 26 seconds. A video preview has no live controller.
3. On a live page, wait for the `vesper-ready` event or check for `window.vesper`. In the browser console, try this sequence to catch the waistband and trigger the guided motion.

```js
const lab = window.vesper
lab.command('reset')
await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
if (await lab.ray([0.05, 1.025, 0.65], [0, 0, -1])) {
  lab.pull(0, -0.11, 0)
  lab.release()
}
console.table(lab.status())
```

The ray origin and pull displacement use metres. The pull is relative to the point initially grabbed. A successful tug sets `target` to 1. For screen-space interaction, use `await lab.grab(x, y)`, then `lab.drag(x, y)` and `lab.release()`. The canvas spans 0 to 1 from the top left on each axis.

`lab.status()` includes the submitted frame count, elapsed simulation time, garment positions, quality scale and discarded physics steps. To measure throughput, use the change in `frame` divided by elapsed wall-clock seconds with the tab visible. Record the canvas resolution and changes in `quality` and `dropped`. This counter measures submitted application frames. Display refresh, compositor delivery and GPU timings require separate measurements.
