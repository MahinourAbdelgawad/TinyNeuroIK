# Code for the experiment: neural IK on the ESP32-S3 (5-DOF arm)

Everything that produced the numbers, tables and figures in the experiment section.

| Folder | What it is | Produces |
|---|---|---|
| `1_training/neural_ik_5dof.ipynb` | Arm model (FK + closed-form IK), dataset, Kamal-style 4-64-64-4 network, training, float32/int8 TFLite export | `kamal5_float32.h`, `kamal5_int8.h`, `kamal5_params.h`, `test_set.csv` |
| `2_firmware/esp32_ik_bench/` | ESP-IDF project, **exactly as it is on your machine** (`P:\esp32_ik_bench\esp32_ik_bench`), including the model headers the board ran | the serial log |
| `2_firmware/esp32_ik_bench/tools/parse_log.py` | Turns the serial log into CSV files | `accuracy.csv`, `latency.csv`, `loop.csv`, `memory.csv`, `predictions_*.csv` |
| `3_results/` | The board's CSV files and the 206 shared test targets | |
| `4_figures/make_figures.py` | Draws Figures 1–3 from the board's CSV files | `fig1_latency.png`, `fig2_error.png`, `fig3_size.png` |
| `5_simulator/arm_ik_simulator.html` | The 3D web simulator (open in a browser); loads `predictions_*.csv` | |

## Pipeline

1. Run the notebook → copy the three `kamal5_*.h` files into `2_firmware/esp32_ik_bench/main/models/`.
2. `idf.py set-target esp32s3`, `idf.py build`, `idf.py -p PORT flash monitor`, save the output as `log.txt`.
3. `python tools/parse_log.py log.txt` → CSV files.
4. `python 4_figures/make_figures.py <folder with the CSV files>` → figures.

Versions on the board: ESP-IDF v6.1, esp-tflite-micro 1.4.3, ESP-NN 1.5.0, 240 MHz, `-O2` (from `dependencies.lock` and `sdkconfig`).

## Which run is which (read before submitting)

- `3_results/board_run_used_in_paper/` is what the Word document's numbers and figures come from (baseline rows only). It was made at 00:30 on Nov 12 (Cairo time) by an **earlier** version of `main.cc` that also ran the Wi-Fi test.
- `main.cc` in `2_firmware` is the **current** version: Wi-Fi test and raw-sample printing removed (edited 00:44). It produced `3_results/board_run_latest_firmware/` (`log.txt` + CSVs, 00:46). Its numbers are within about 1% of the paper's; accuracy and memory are identical.
- The measurement code for the baseline is the same in both versions. For code and numbers to match exactly, use `board_run_latest_firmware` in the paper.
- The model headers in `2_firmware/.../models/` came from your own notebook run. Re-running the notebook gives slightly different weights (and different accuracy), so keep these headers if you want to reproduce the board's results.
- `2_firmware/esp32_ik_bench/README.md` still describes the Wi-Fi test; the current `main.cc` no longer runs it.
