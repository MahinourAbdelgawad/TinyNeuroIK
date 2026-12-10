# TinyNeuroIK

Benchmarks closed-form, float32, and int8 inverse kinematics for a simulated five-degree-of-freedom arm. The solvers run on an ESP32-S3.

- [Training](1_training/neural_ik_5dof.ipynb) generates the dataset, trains the neural solver, and exports both model formats.
- [Firmware](2_firmware/esp32_ik_bench/) runs the benchmarks and includes the model headers used on the board.
- [Results](3_results/) contains the saved measurements and test targets.
- [Figures](4_figures/make_figures.py) generates the paper plots from the saved results.
- [Simulator](5_simulator/arm_ik_simulator.html) visualizes the arm and loads prediction CSVs.

## Run the benchmark

With ESP-IDF configured, run `idf.py set-target esp32s3` and `idf.py build` from `2_firmware/esp32_ik_bench/`. Flash the board with `idf.py -p PORT flash monitor`, replacing `PORT` with your serial port. Save the serial output as `log.txt` and convert it to CSV with `python tools/parse_log.py log.txt`.

To regenerate the paper plots, run `python 4_figures/make_figures.py` from the repository root with NumPy, pandas, and Matplotlib installed. The script defaults to `3_results/board_run_used_in_paper/`. Those results came from an earlier firmware revision. Measurements from the current firmware are saved separately in `3_results/board_run_latest_firmware/`.
