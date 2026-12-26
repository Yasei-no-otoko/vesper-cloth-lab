# VESPER Cloth Lab

[![A faceless fitting mannequin in a short indigo shirt and teal boxers, against a dark green studio backdrop](assets/share.jpg)](https://vesper-cloth-lab.yasei-no-otoko.chatgpt.site/?demo=sleeves)

**[Try the sleeve demo](https://vesper-cloth-lab.yasei-no-otoko.chatgpt.site/?demo=sleeves)** · [Open the studio](https://vesper-cloth-lab.yasei-no-otoko.chatgpt.site/) · [Watch 32 seconds](https://vesper-cloth-lab.yasei-no-otoko.chatgpt.site/?preview=1) · [Build and verify](REPRODUCING.md)

Watch the shoulder seams open. The shirt slips over the hands, hangs for a beat, then finds its way back up both arms. Pause as the fingertips meet the cuffs and pull the fabric sideways. The wrinkles follow your hand.

Both garments stay in the simulation the whole time. A WebAssembly controller guides the route to the hanger. WebGPU solves how the cloth folds, stretches and brushes against itself along the way.

## Try it

1. Press **T** to pause or resume the sleeve demo. Drag the background to orbit the mannequin and scroll to zoom.
2. Press **R** to reset. Drag the middle of the shirt, then press **S** to see where the fabric stretches. Compare that with a pull at the collar.
3. Select **Boxers** and pull down on the waistband to send them to the hanger. Pull the hanging waistband upward to put them back on.

| Action | Controls |
| --- | --- |
| Select boxers or shirt | **1** or **2** |
| Move the selected garment | **Space** to toggle, **←** / **→** to adjust, **Home** / **End** for the endpoints |
| Change color or show strain | **C** or **S** |
| Switch wind or body motion on and off | **W** or **M** |
| Frame the whole figure or hide controls | **F** or **H** |
| Release the fabric and restore controls | **Esc** |

On a touch screen, drag with one finger to pull or orbit. Use two fingers to turn and zoom. A keyboard-focused button retains its usual **Space** action.

## Run locally

Python 3 is enough to stage the supplied WebAssembly binary and start a loopback server. Run both commands from the repository root.

```sh
python -B tools/stage.py
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Open [the local demo](http://127.0.0.1:8080/?demo=sleeves) in a hardware-accelerated WebGPU browser. The app also uses WebAssembly SIMD and gzip decompression. If the live renderer cannot start, the page offers the bundled recording with chapter controls. The browser fetches its runtime files from the same origin.

## Inside one step

| Stage | What runs |
| --- | --- |
| [Controller](src/rig.cpp) · [JS bridge](src/rig.js) | A 180 Hz controller sets the grippers, advances the pose and tests pointer rays against the cloth and fitting form. |
| [Solver](src/solver.js) · [WGSL](src/solver.wgsl) | Three sweeps through nine independent vertex groups update 6,671 boxer vertices and 8,089 shirt vertices. A 4 mm distance field handles contact with the mannequin. |
| [Cloth contact](src/contact.js) | A spatial hash finds nearby triangles and edges. Separating planes limit motion between layers before the friction pass. |
| [Surface](src/geometry.js) · [Renderer](src/renderer.js) | The GPU generates 62,129 garment surface vertices, including the rolled edges. A shadow pass, fabric shading and a final resolve produce the displayed image. |

A 60 fps frame normally advances three physics steps. The app limits catch-up to eight steps per frame, adapts its resolution under load and suspends animation in background tabs. The controller guides dressing, and extreme pulls can still cause intersections.

[Rebuild the WebAssembly module, verify the sample and inspect the live API](REPRODUCING.md).

## Credits and rights

Created by [Yasei-no-otoko](https://github.com/Yasei-no-otoko) with OpenAI Codex. See [credits, research and asset terms](NOTICE.md). The [MIT license](LICENSE) covers original software and technical documentation. Sample data, artwork and video are excluded. Both typefaces retain their own SIL Open Font License.
