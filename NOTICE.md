# VESPER Cloth Lab · Credits and rights

## Original software

Copyright © 2026 [Yasei-no-otoko](https://github.com/Yasei-no-otoko).

The [MIT license](LICENSE) applies to the original program and its technical documentation. This includes the application logic, interface code, JavaScript modules, WGSL shaders, the WebAssembly controller in `src/rig.cpp`, its compiled `assets/rig.wasm`, and the build and packaging scripts.

## Sample data and artwork

The following materials accompany the demo and are excluded from the MIT grant. All rights in these materials are reserved by their respective owners.

| Material | Origin |
| --- | --- |
| `assets/atelier.vcz` | Precomputed VESPER clothing patterns, simulation topology, fitting form and hanger geometry. The Web app unpacks this data locally. |
| `assets/studio.mp4` | A 32-second capture of the WebGPU fitting demo. |
| `assets/cover.jpg`, `assets/share.jpg` | VESPER preview and sharing artwork featuring the fitting scene. |
| `favicon.svg`, the VESPER wordmark, icons and garment marks | Visual identity and interface artwork. |

The software license conveys no trademark rights. The sample data is a fixed build input. The production tools that created the geometry are outside this distribution.

## Typefaces

The font files retain their [SIL Open Font License 1.1](https://openfontlicense.org/open-font-license-official-text/). Keep each copyright notice and its accompanying license with the respective file.

| Typeface | Copyright | License |
| --- | --- | --- |
| [Libre Caslon Display](https://github.com/impallari/Libre-Caslon-Display) | 2012 The Libre Caslon Display Authors | [caslon-OFL.txt](assets/caslon-OFL.txt) |
| [DM Sans](https://github.com/googlefonts/dm-fonts) | 2014 The DM Sans Project Authors | [dmsans-OFL.txt](assets/dmsans-OFL.txt) |

## Build tools

The optional WebAssembly rebuild uses Clang's `wasm_simd128.h` from the installed toolchain. The [LLVM project license](https://llvm.org/LICENSE.txt) is Apache 2.0 with LLVM exceptions. This repository does not distribute the compiler, linker or their header files.

## Research

- [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/) by Chen, Liu, Yang and Yuksel inspired the per-vertex implicit solve.
- [Divide and Truncate](https://ankachan.github.io/Projects/DAT/) by Chen, Hsu, Ayman and Macklin inspired the separating-plane constraints in the cloth contact pass.
- [Strain Based Dynamics](https://matthias-research.github.io/pages/publications/strainBasedDynamics.pdf) and [Unified Particle Physics for Real-Time Applications](https://mmacklin.com/uppfrta_preprint.pdf) informed the treatment of material directions and contact friction.

These references describe the underlying methods. The implementation adapts them to guided dressing with a moving frame for each garment, compressible layers and a bounded step budget. It makes no general guarantee of intersection-free motion.
