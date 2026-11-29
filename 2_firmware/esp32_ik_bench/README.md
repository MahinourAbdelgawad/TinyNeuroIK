# ESP32-S3 inverse-kinematics test bench

Runs three IK solvers on the ESP32-S3 and measures everything the experiment needs:

| Solver | What it is |
|---|---|
| `closed_form` | the exact formula (`main/arm.c`) |
| `nn_f32` | the Kamal-style 4-64-64-4 network, float32, TensorFlow Lite Micro |
| `nn_int8` | the same network, int8 |
| `nn_f32_invoke_only`, `nn_int8_invoke_only` | only the network call, without the input scaling and output decoding (for a time breakdown) |

| Measurement | Details |
|---|---|
| Accuracy | tip error on the simulator's 200 random targets (mean, p95, max, max pitch error), checked with forward kinematics on the chip |
| Single-call latency | 10,000 calls per solver, CPU cycle counter: min, mean, median, p99, p99.9, max, std |
| Control loop | the solver called inside a periodic FreeRTOS task at 200, 500 and 1000 Hz (2,000 steps each): execution time, start jitter, worst response time, deadline misses |
| Memory | model size in flash, tensor arena used, free heap, minimum free stack (plus `idf.py size` for the whole program) |

The test targets are generated on the chip with an exact copy of the web simulator's generator, so the ids (S1–S6, 0–199) match the simulator and the notebook.

## Steps

1. **Install ESP-IDF v5.1 or newer** (Espressif's installer or VS Code extension).
2. **Copy the model files.** Run the notebook, then copy these three files from its `outputs/` folder into `main/models/`:
   `kamal5_float32.h`, `kamal5_int8.h`, `kamal5_params.h`.
3. **Build** (from this folder, in the ESP-IDF terminal):
   ```
   idf.py set-target esp32s3
   idf.py build
   idf.py size              # total flash and RAM use: note these numbers for the paper
   idf.py size-components   # how much of it is TensorFlow Lite Micro
   ```
   The first build downloads `esp-tflite-micro` automatically.
4. **Flash and save the output to a file** (replace the port):
   - Linux / macOS: `idf.py -p /dev/ttyUSB0 flash monitor | tee log.txt`
   - Windows PowerShell: `idf.py -p COM5 flash monitor | Tee-Object log.txt`

   Wait for the line `DONE` (about 3 minutes), then press `Ctrl+]` to leave the monitor.
   If nothing appears and your board is connected through its native USB port, run `idf.py menuconfig` and set *Component config → ESP System Settings → Channel for console output* to *USB Serial/JTAG*.
5. **Make the tables** (needs Python):
   ```
   python tools/parse_log.py log.txt
   ```
   Results go to `bench_results/`: `accuracy.csv`, `latency.csv`, `loop.csv`, `memory.csv`, and `predictions_<solver>.csv`, which you can open in the web simulator with **Load file…** to see the chip's answers in 3D.

## Settings (top of `main/main.cc`)

| Setting | Default | Meaning |
|---|---|---|
| `N_ISOLATED` | 10000 | calls per single-call test |
| `N_LOOP` | 2000 | steps per control-loop test |
| `ARENA_BYTES` | 16 KB | TensorFlow Lite Micro working memory per model |

The arm dimensions are in `main/arm.h` and must match the notebook and the simulator.

## What the numbers mean

- **Latency:** time for one IK solve, measured with the CPU cycle counter (240 MHz, so about 4 ns resolution). p99 = 99% of calls are faster than this; p99.9 = 99.9%; max = the slowest call seen.
- **Start jitter:** how late the control step started compared with its scheduled time.
- **Response time:** from the scheduled start of a step to the moment the joint angles are ready. A **deadline miss** is a step whose response time is longer than the loop period.
- The measurements deliberately include normal interrupts (e.g. the system tick): that is what a real controller experiences, and it is where the worst cases come from.

## Check before using the results

- The on-chip `ACC` lines for `nn_f32` and `nn_int8` should match the notebook's TFLite accuracy closely. If they do not, the model files or the input scaling do not match.
- This chip is an **ESP32-S3**. Unlike the classic ESP32, it has vector instructions that Espressif's ESP-NN library uses to speed up int8 layers, so int8 results on the S3 do not carry over to the classic ESP32. State the exact chip in the paper.
- The control loop uses the FreeRTOS tick (1 kHz), so 1000 Hz is the fastest loop rate tested.
- There is no physical arm: accuracy is checked with forward kinematics, as in the notebook.
