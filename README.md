# LiveCaption

Live captions **and** live translation for the audio of any app (or the whole
system), shown in a small always-on-top overlay. Everything runs locally:
CPU first, with optional GPU offload. No account, no cloud.

```
 ┌──────────────────────────────────────────────────────────────┐
 │ You can only connect them looking backwards.                 │  ← previous
 │ Man kann sie nur rückwärts verknüpfen.                       │
 │ So you have to trust that the dots will somehow connect      │  ← live
 │ Also muss man darauf vertrauen, dass die Punkte irgendwie …  │
 │ capturing Firefox · translation 1100 ms                      │
 └──────────────────────────────────────────────────────────────┘
```

## Install & run

Download the archive for your platform from
[Releases](https://github.com/Eritar/ASR_Translator/releases), unpack and run it.
"Latest build" is rebuilt on every push to `main`, while `v*` releases stay fixed:

| Platform | Requirements | Run |
|---|---|---|
| Windows 10 (build 20348+) / 11, x64 | none | `livecaption.exe` |
| Linux x64 (glibc 2.35+, PulseAudio or PipeWire) | none | `./livecaption` |
| macOS 14.4+ on Apple silicon | none | open `LiveCaption.app` |

On first start it downloads the models (about 2.2 GB for the defaults) and a
prebuilt `llama-server` into your cache folder, with a progress bar. Later
starts take a few seconds.

* **macOS:** the build is unsigned. Right-click → Open the first time. macOS
  then asks for permission to record system audio.
* **Windows:** SmartScreen may warn about the unsigned exe. Choose "More info" →
  "Run anyway".

Hover over the overlay for **Settings** and **×** (quit), or double-click
it. Drag to move it, and use the ◢ corner to resize.

## How it works

```
app audio ─▶ capture ─▶ 16 kHz mono ─▶ Silero VAD ─▶ speech engine ─▶ captions ─▶ Hy-MT3 (llama-server) ─▶ overlay
```

* **Capture**
  * Windows: WASAPI process loopback, which also captures the app's child processes.
  * Linux: PulseAudio API, which PipeWire also serves, recording one stream's monitor.
  * macOS: Core Audio process taps.
  * Each platform can also capture the whole system output.
* **Speech** runs through [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), in-process:
  * **Nemotron 3.5 ASR streaming 0.6B** (default, Q8_0): true cache-aware
    streaming, so words appear about 0.3 s after they are spoken. 32 locales.
  * **Parakeet TDT 0.6B v3**: about twice as accurate on 25 European
    languages, but offline-only. It is made live by re-decoding the current
    utterance every 400 ms.
  * **Qwen3-ASR 0.6B**: much better on Chinese, Japanese and Korean. Same
    re-decoding approach, every 800 ms.
  * Silero VAD decides when an utterance ends, and it pauses the engine
    during silence.
* **Translation**: [Hy-MT3 1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF)
  (102 languages, Q4_K_M by default), served by llama.cpp's `llama-server` as
  a sidecar process.
  * Captions in progress are re-translated whenever the translator is free.
  * Finished captions always get a final translation, using the previous
    captions as context.
  * Greedy decoding plus prefix-preserving display keeps the text from
    flickering.
  * Optional: [Hy-MT3 StreamRevise](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF),
    a fine-tune for live subtitles that only covers zh/en/ja targets.

## Command line

```
livecaption                      # overlay with saved settings
livecaption --list-sources       # apps currently playing audio
livecaption --app firefox --tgt ja
livecaption --headless --app vlc --tgt de           # print to terminal
livecaption --headless --wav talk.wav --src en-US --tgt fr   # test with a file
```

Other flags: `--asr nemotron|parakeet|qwen3`, `--mt q4|q8|revise`, `--gpu`,
`--no-partials`, `--no-context`, `--att-right 0|3|6|13`, `--pause-ms`,
`--asr-threads`, `--mt-threads`. Set `LIVECAPTION_LLAMA_SERVER=/path/to/llama-server`
to use your own llama.cpp build, for example one with CUDA.

## Latency knobs

| Setting | Effect |
|---|---|
| Speech lookahead (Nemotron) | 0 / 240 / 480 / 1040 ms of right context. Less lookahead means faster but less accurate captions. Default 240 ms. |
| Pause that ends a caption | 600 ms by default. Lower values finalize sooner but split sentences more. |
| Caption splitting | Continuous speech is cut at sentence ends, and long sentences also at commas or semicolons (Captions tab, `--max-chars`, `--no-clause-split`). Shorter captions appear sooner. |
| Live translation | Translates captions while they're spoken. Turn it off for calmer text that appears about 1 s later. |
| Translation model | Q4_K_M is about 1.4× faster than Q8_0 on CPU. |
| GPU | Metal on Mac, Vulkan on Windows/Linux. Each part falls back to CPU if no GPU is usable. |

## Building

```
cargo build --release                    # CPU only
cargo build --release --features vulkan  # + Vulkan (needs Vulkan SDK / glslc)
cargo build --release --features metal   # macOS
```

Linux build dependencies: `cmake pkg-config libpulse-dev` (plus `libvulkan-dev glslc`
for Vulkan). CI builds all three platforms; see `.github/workflows/build.yml`.

## Troubleshooting

* **Logs:** every run writes `livecaption.log` to the cache folder, and the
  previous run's log is kept as `livecaption.prev.log`. The Audio & speech tab
  of the settings shows the exact path. If the app closes unexpectedly, that
  log says whether the window was closed, the process got a termination
  signal, or something panicked.
* **macOS:** a hard crash also leaves a report in
  `~/Library/Logs/DiagnosticReports/livecaption-*.ips`.

## Known limitations

* Arabic, Hebrew and other right-to-left scripts render unshaped (egui has no
  bidi shaping).
* Per-app capture on macOS taps the processes that exist when capture starts.
  New helper processes, such as a new browser tab's audio process, are
  picked up within about 3 s.
* Model licenses:
  * Nemotron: OpenMDW-1.1
  * Parakeet: CC-BY-4.0
  * Qwen3-ASR: Apache-2.0
  * Hy-MT3: Apache-2.0
  * Silero VAD: MIT
