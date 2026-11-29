# Architecture — `stable-diffusion.cpp` (Fork `sjseo298/stable-diffusion.cpp`)

> Technical architecture reference for `stable-diffusion.cpp` as used and maintained in the `llamacppselector` Apple Silicon ecosystem.
> Upstream repository: [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp). Fork repository: [`sjseo298/stable-diffusion.cpp`](https://github.com/sjseo298/stable-diffusion.cpp).

---

## 1. System Overview

`stable-diffusion.cpp` is a C/C++ inference engine for image and video diffusion models (FLUX, Qwen-Image, Qwen-Image-Edit, SDXL, SD3, Wan, HunyuanVideo, etc.) built on **`ggml`**. On macOS Apple Silicon, it runs on Metal (`-DSD_METAL=ON`) and exposes both a CLI (`sd-cli`) and an HTTP server (`sd-server`) supporting OpenAI (`/v1/images/generations`), Automatic1111 (`/sdapi/v1/txt2img`, `/sdapi/v1/img2img`, `/sdapi/v1/progress`, `/sdapi/v1/interrupt`), and native async (`/sdcpp/v1/*`) APIs.

```
┌──────────────────────────────────────────────────────────────────────┐
│  Applications (examples/)                                            │
│    examples/server/ (sd-server: OpenAI, sdapi, sdcpp async APIs)     │
│    examples/cli/    (sd-cli: txt2img, img2img, vid_gen, convert)     │
├──────────────────────────────────────────────────────────────────────┤
│  Public C API (include/stable-diffusion.h, src/api/)                 │
│    Options, generation requests, translation to DGL                  │
├──────────────────────────────────────────────────────────────────────┤
│  Diffusion Runtime & Models (src/)                                   │
│    src/dgl/          Diffusion Graph Language compiler & built-ins   │
│    src/model/        Diffusion architectures (FLUX, Qwen-Image, ...) │
│    src/model_io/     GGUF, safetensors, pickle loaders               │
│    src/runtime/      Sampling, denoising, guidance, VAE tiling, cache│
│    src/conditioning/ Prompt encoding & conditioning                  │
│    src/tokenizers/   Text tokenizers (vocab in src/tokenizers/vocab/)│
│    src/extensions/   LoRA, ControlNet, PhotoMaker, etc.              │
├──────────────────────────────────────────────────────────────────────┤
│  Core & Tensor Backend (src/core/, ggml/, thirdparty/)               │
│    ggml/ (submodule: Metal GPU backend, quantized tensors)           │
│    thirdparty/ (libwebm, libwebp submodules + vendored helpers)      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Directory Map

| Path | Responsibility |
|---|---|
| `include/stable-diffusion.h` | Stable public C API header. |
| `src/api/` | Public API implementation and request translation to DGL. |
| `src/core/` | Shared `sd::Tensor` wrapper, ggml graph/backend integration, RNG, utilities. |
| `src/dgl/` | Diffusion Graph Language compilation, execution, and built-in operations (see `docs/development/dgl.md`). |
| `src/model/` | Model families and components (denoisers, VAEs, vision/text encoders). |
| `src/model_io/` | GGUF, safetensors, and pickle checkpoint readers/writers. |
| `src/runtime/` | Samplers, schedulers, guidance, caching, preprocessing, and VAE tiling. |
| `src/conditioning/`, `src/tokenizers/`, `src/extensions/` | Text conditioning, tokenizers, and optional adapters/LoRAs. |
| `examples/server/` | `sd-server` HTTP server (embedded WebUI frontend in `examples/server/frontend/` is disabled in local builds via `-DSD_SERVER_BUILD_FRONTEND=OFF`). |
| `examples/cli/` | `sd-cli` command-line tool. |
| `ggml/`, `thirdparty/libwebm`, `thirdparty/libwebp` | Required git submodules (must be initialized before compiling). |
| `build/bin/` | Compiled Release binaries (`sd-cli`, `sd-server`) consumed by `llamacppselector`. |

---

## 3. Build & Runtime Contracts with `llamacppselector`

`llamacppselector` (`SDProvider`, `SmartProxyServer`, `ImageJobTracker`, `ImageEditsSupport`, `EngineUpdater.Component.stableDiffusion`) depends on:

- **Required CMake flags (Apple Silicon Release)**:
  ```sh
  cmake -B build -DSD_METAL=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build build --config Release -j$(sysctl -n hw.ncpu)
  ```
  (`SD_SERVER_BUILD_FRONTEND=OFF` avoids requiring `pnpm`/Node for the embedded WebUI while keeping all HTTP APIs active.)
- **Submodules**: `ggml`, `thirdparty/libwebm`, and `thirdparty/libwebp` must remain initialized (`git submodule update --init --recursive`).
- **Endpoints relied upon by `llamacppselector` proxy**:
  - `GET /v1/models`: readiness probe (returns `200` even before weights are loaded; `sd-server` has no `/health`).
  - `POST /sdapi/v1/txt2img` & `POST /sdapi/v1/img2img`: generation and editing paths that activate `g_preview` for live progress and cancellation.
  - `GET /sdapi/v1/progress` & `POST /sdapi/v1/interrupt`: step/ETA telemetry and cancellation.
  - `POST /sdcpp/v1/*`: direct backend async jobs, video, and structured LoRAs (port `29996`).
- **Recipe & component flags**: `--model`, `--diffusion-model`, `--clip_l`, `--t5xxl`, `--vae`, `--llm`, `--llm_vision`, `--model-dir`, `--vae-tiling`, `--offload-to-cpu`, `--max-vram`.

---

## 4. Fork Extensions Status

- **Current fork delta vs `upstream/master`**: `0` net code diff (clean tracking fork; an earlier experimental `/v1/chat/completions` extension was intentionally reverted in `b2e9e89` in favor of `llamacppselector`'s gated LLM+SD co-residency).
- Any future fork enhancements added to `sjseo298/stable-diffusion.cpp` must be documented in this section and in `AGENTS.md`.
