> [!NOTE]
> This fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) adds T=2 recurrent-depth loop adapters (`--loop-adapter`) to `v0.40.0` for [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next.md#looped-t2-adapter) on AMD Strix Halo (`gfx1151`). The adapter works with AR, MTP and DFlash2.
>
> Benchmark configuration
>
> - **Target quantization** [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL).
> - **T=2 adapter** [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
> - **Draft models** Shared Q8_0 MTP and [incoai DFlash2 Q4_K_M](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF).
>
> Measured December 5, 2026 on Strix Halo (`gfx1151`, balanced power profile) with the v0.40.0 fork at `d5ffbeb`. `gufo bench -d 0,4096 -p 2048 -n 128 -r 2` times prompt processing (pp) and greedy generation (tg) separately. At depth 0, generation starts from a 16-token prefix. Rates are the mean ± sample standard deviation in tok/s. T=1 uses the base model and T=2 adds the loop adapter.
>
> | Mode | Prefix depth (tokens) | T=1 pp | T=1 tg | T=2 pp | T=2 tg |
> | --- | ---: | ---: | ---: | ---: | ---: |
> | AR | 0 | 1,859.31 ± 1.28 | 31.56 ± 0.58 | 1,279.92 ± 36.05 | 22.61 ± 0.42 |
> | AR | 4,096 | 1,644.77 ± 2.74 | 30.92 ± 0.41 | 1,161.88 ± 1.60 | 21.70 ± 0.19 |
> | MTP | 0 | 1,768.38 ± 10.91 | 54.94 ± 0.61 | 1,237.72 ± 41.52 | 46.02 ± 0.68 |
> | MTP | 4,096 | 1,570.93 ± 0.14 | 61.41 ± 0.58 | 1,129.77 ± 0.32 | 38.37 ± 0.11 |
> | DFlash2 | 0 | 1,813.20 ± 2.81 | 56.23 ± 0.57 | 1,261.79 ± 49.37 | 44.08 ± 0.90 |
> | DFlash2 | 4,096 | 1,569.16 ± 1.23 | 58.58 ± 0.32 | 1,136.53 ± 1.57 | 40.98 ± 0.16 |
>
> The T=2 DFlash2 cells at depth 4,096 use five repetitions (`-d 4096 -r 5`). MTP and DFlash2 produced the same 128 tokens as AR at each matching T and depth.
>
> ```sh
> gufo serve llm --model flash-next-q4 \
>   --loop-adapter /path/to/loop_adapter.safetensors
> ```
>
> See [Looped T=2 adapter](docs/models/qwen3.8-flash-next.md#looped-t2-adapter) for file requirements and usage.

# Gufo: The ***Open Source*** Strix Halo AI engine

<p align="center">
  <img src="assets/gufo-logo.jpg" alt="Gufo logo" width="180">
</p>

<p align="center">
  <a href="https://github.com/gufo-org/gufo/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/gufo-org/gufo?label=release&amp;logo=github&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="https://gufo.blog/docs"><img alt="Documentation" src="https://img.shields.io/badge/docs-gufo.blog-2f5d3a?logo=readthedocs&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="docs/extension-api.md#versions"><img alt="Extension API series" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fgufo-org%2Fgufo%2Fmain%2Finclude%2Fgufo%2Fext%2Fapi-series.json&amp;query=%24.minor&amp;prefix=0.&amp;label=extension%20API&amp;logo=cplusplus&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/github/license/gufo-org/gufo?logo=opensourceinitiative&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
</p>

Gufo is an open-source inference engine for one machine: AMD Strix Halo, the
Ryzen AI MAX+ 395 with its Radeon 8060S (`gfx1151`) and up to 128 GiB of
unified memory. It serves text, embedding, speech, image and video models over
OpenAI-compatible APIs, from a single binary with kernels tuned for that chip.
It runs on Linux, where releases are built and tested, and natively on
Windows.

Gufo supports one model per use case, the best that fits, and checks each one
against the original before optimizing it. Its cache is built for coding agents
that resend long conversations, and extensions let you bring your own model.

## Models

| Model | What it does | Weights license |
| --- | --- | --- |
| [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next.md) | Text and images | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |
| [Qwen3.8 27B](docs/models/qwen3.8-27b.md) | Text and images | Apache 2.0 |
| [Qwen4 35B-A3B](docs/models/qwen4-35b-a3b.md) | Text and images | Apache 2.0 |
| [DeepSeek V4 Flash](docs/models/deepseek-v4-flash.md) | Text | MIT |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md) | Text and images | Apache 2.0 |
| [EmbeddingGemma 2](docs/models/embeddinggemma-2.md) | Embeddings for text, images, audio and video | Apache 2.0 |
| [Qwen3-Reranker 0.6B](docs/models/qwen3-reranker-0.6b.md) | Reranking search results | Apache 2.0 |
| [Qwen3-ASR 1.7B](docs/models/qwen3-asr.md) | Speech to text | Apache 2.0 |
| [Qwen3-TTS 1.7B](docs/models/qwen3-tts.md) | Text to speech and voice cloning | Apache 2.0 |
| [Qwen-Image-2.1](docs/models/qwen-image-2.1.md) | Image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), non-commercial |
| [Qwen-Image-2.1-Turbo](docs/models/qwen-image-2.1.md#qwen-image-21-turbo) | Eight-step image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), non-commercial |
| [MiniMax H3](docs/models/minimax-h3.md) | Video with sound | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [Loom packages](docs/models/loom.md) | Every [loom-fun](https://huggingface.co/loom-fun) text package on AMD Loom kernels | Each model's own |

Each model page lists the files to download, the modes and the measured speed.
Gufo's own code is MIT; the weights keep their publishers' terms.

Extensions add more models without changing Gufo. With `gufo` set up as in the
[quickstart](#quickstart), install a reviewed one from the
[extension registry](https://github.com/gufo-org/gufo-extension):

```sh
gufo extension install lfm3
```

[Extensions](docs/extensions.md) explains what that runs and how to trust it;
the [catalogue](https://gufo.blog/extensions) lists the official and community
extensions.

## Quickstart

Download Qwen3.8 Flash-Next and its DFlash2 draft model:

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision d96201194f103c906994f283f504209dc8d2a10c \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/flash-next
hf download incoai/Qwen3.8-Flash-Next-DFlash2-GGUF \
  --revision 4f5a39be8f0a9e9a573ac9824251830a8f4096d9 \
  --include "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf" \
  --local-dir models/flash-next
```

Define `gufo` to run in the container, with the GPU and the models folder:

```sh
gufo() {
  podman run --rm -it --network host \
    --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups \
    --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
    --ulimit memlock=-1 \
    -v ./models:/models:ro \
    -v gufo-extensions:/home/gufo/.local/share/gufo/extensions \
    ghcr.io/gufo-org/toolboxes/gufo-runtime:latest gufo "$@"
}
```

Serve the model, then ask it something from another terminal:

```sh
gufo serve llm --served-model-name flash-next \
  --model /models/flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative dflash2 --dflash-model /models/flash-next/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf

curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Say something"}]}'
```

Any OpenAI client works with the base URL `http://localhost:8080/v1`: Open
WebUI, the OpenAI SDKs, Codex and other agents. If the GPU isn't found, see
[troubleshooting](docs/troubleshooting.md#the-gpu-isnt-found). For the Debian
package, Nix, a source build or Windows, see [install](docs/install.md).

## Documentation

The documentation is on [gufo.blog/docs](https://gufo.blog/docs), one version
per release, and in [`docs/`](docs/README.md) for the development version.

- **Get started:** [install](docs/install.md), [models](docs/models/README.md),
  [command line](docs/cli.md), [server API](docs/server.md).
- **Run it well:** [cache](docs/cache.md),
  [troubleshooting](docs/troubleshooting.md), [benchmarks](docs/benchmarks.md),
  [versions](docs/versions.md).
- **Extend it:** [extensions](docs/extensions.md),
  [writing an extension](docs/writing-extensions.md),
  [extension API](docs/extension-api.md).

The [changelog](CHANGELOG.md) and [releases](https://github.com/gufo-org/gufo/releases)
list what changed.

## Principles

- **One machine.** Every kernel is tuned for Strix Halo with 128 GiB. Smaller
  memory configurations work for the models that fit.
- **The best model per use case.** Fewer models means less code to maintain and
  more time to optimize and test each one. Each model keeps its own kernels, so
  a change to one can't break another.
- **Quality before speed.** Every model has a quality report that compares it
  with an independent reference; an optimization that changes the output isn't
  one.
- **Real workloads.** Concurrent requests, cancellation and long conversations
  are first-class, not afterthoughts.
- **Small production footprint.** Few runtime dependencies; development and
  reference tools stay out of the package.

## Contributing

Contributions are welcome: Gufo needs the Strix Halo community to keep
improving. [CONTRIBUTING.md](CONTRIBUTING.md) explains what belongs in Gufo
and what belongs in an extension. To add a model without changing Gufo,
[write an extension](docs/writing-extensions.md).

Community projects built on Gufo include
[Gufo RDMA for Dual Strix Halo](https://github.com/neuhaus/gufo), which runs
models across two machines and isn't merged yet.

## License

Gufo's original code is [MIT licensed](LICENSE). Its design builds on other
open-source engines, listed in [reference projects](docs/reference-projects.md). Adapted code and dependencies
keep their own notices in [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`, installed
under `share/licenses/gufo`. Model weights aren't bundled and keep their
publishers' terms.
