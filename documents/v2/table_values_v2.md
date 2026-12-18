# Table values for the v2 Students (2026-10-16). In the paper as Student-S = w1, Student-L = w1.5

Student: `students_scale:QDeep {w:1.5, dense (16,6)}` (default) and `QDeep w1` (alternative).
Sources: `E2E4RAD/data/scores_v2_fpga.csv`, `plots/frontiers_v2[_qdeep_w1]/`,
cleopatra `E2E4RAD/fpga_builds/<design>/build_hw_rel` (post-route reports, csynth reports, host stdout).

## Figure 3 (Teacher–Student Pearson r, Python Student)
| | paper | w1.5 | w1 |
|---|---|---|---|
| Cosmic | 0.75 | 0.906 | 0.872 |
| BNB (all; no longer shown) | 0.77 | 0.962 | 0.951 |
| νe CC | 0.75 | 0.967 | 0.955 |
| νμ CC (BNB) | — | 0.960 | 0.949 |
| νμ NC (BNB) | — | 0.965 | 0.952 |

## Performance (νe CC held-out 9,452 vs cosmic test 16,358; ± is the binomial error)
| | AUC | ε@10% | ε@1% | ε@0.1% |
|---|---|---|---|---|
| Teacher | 0.953 | 0.883 | 0.723 | 0.436 |
| paper Student (FPGA) | 0.937 | — | 0.55 | — |
| w1.5 Python | 0.959 | 0.898 | 0.737 | 0.443 |
| w1.5 FPGA | 0.959 | 0.897 | 0.736 | 0.445 |
| w1 FPGA | 0.962 | 0.903 | 0.730 | 0.433 |
BNB, w1.5 FPGA: AUC 0.598, ε@10% 0.245, ε@1% 0.097, ε@0.1% 0.028 (Teacher 0.593 / 0.230 / 0.094 / 0.029).
Since 2026-10-17 the paper shows the BNB set split by truth interaction (`label_bnb_interactions_v2.py` →
`data/scores_v2_fpga_interaction.csv`; antineutrinos grouped by flavor; the 81 νe CC + 15 νe NC BNB images are not shown).
Full table rows: last block of `paper_numbers_v2.py`. AUC / ε@10% / ε@1% / ε@0.1% [%]:
| | νμ CC (12,305) | νμ NC (3,351) |
|---|---|---|
| Normalized ADC sum | 0.655 / 25.7 / 4.4 / 0.4 | 0.542 / 15.2 / 2.0 / 0.2 |
| Teacher | 0.575 / 20.5 / 8.0 / 2.5 | 0.651 / 31.4 / 13.5 / 4.1 |
| w1 FPGA (S) | 0.589 / 22.6 / 7.7 / 2.2 | 0.667 / 34.8 / 13.5 / 4.1 |
| w1.5 FPGA (L) | 0.579 / 21.7 / 8.2 / 2.3 | 0.664 / 33.5 / 14.1 / 3.9 |

## FPGA vs C-sim vs Python (51,013 images)
| | max abs(FPGA − C-sim) | C-sim − Python mean / max |
|---|---|---|
| w1.5 | 1.8e-4 | −0.0018 / 0.0076 |
| w1 | 3.2e-4 | −0.0014 / 0.0079 |
(paper requirement < 5e-4: met). The host's built-in check reports "mismatches" for every reference ≥ 2.0;
this is a host bug (the reference is parsed into `ap_ufixed<16,1>`, which wraps values ≥ 2), not a kernel error.

## Model sizes
| | Parameters | Weight size [KiB] |
|---|---|---|
| Python Student w1.5 (32-bit float) | 3,530 | 13.8 |
| HLS Student w1.5 (fixed point; BN folded, 3,472 stored values) | 3,530 | 6.7 |
| Python Student w1 | 1,614 | 6.3 |
| HLS Student w1 (1,575 stored values) | 1,614 | 3.0 |
| paper Student HLS | 897 | 1.5 (paper says 1.6) |

## Utilization (one CU; one SLR = 1,344 BRAM18 / 3,072 DSP / 864k FF / 432k LUT / 320 URAM)
Post-route (Vivado, `impl_1_kernel_util_routed.rpt`), recommended for v2:
| | BRAM | DSP | FF | LUT | URAM |
|---|---|---|---|---|---|
| w1.5 | 75 (5.6%) | 527 (17.2%) | 44,367 (5.1%) | 36,451 (8.4%) | 6 (1.9%) |
| w1 | 54 (4.0%) | 348 (11.3%) | 32,711 (3.8%) | 27,332 (6.3%) | 4 (1.3%) |
| paper | 13 | 514 | 16,277 | 24,064 | 0 |
HLS estimates (what the paper table currently shows):
| | BRAM | DSP | FF | LUT |
|---|---|---|---|---|
| w1.5 | 211 | 527 | 85,507 | 90,057 (20.8% SLR) |
| w1 | 151 | 350 | 54,896 | 67,047 |
| paper | 51 | 522 | 26,189 | 49,625 |
Note: the post-route BRAM count is in 36-kb tiles; the HLS count is in 18-kb units.

## Latency / throughput
Both v2 kernels closed timing at 300 MHz (WNS +0.013 ns for w1, +0.006 ns for w1.5); paper: 285 MHz.
| | latency [cycles] | II [cycles] | latency [µs] | II [µs] | end to end [µs] (padded throughput) |
|---|---|---|---|---|---|
| w1.5 | 13,081 | 13,072 | 43.6 | 43.6 | 49.6 (20,145/s) |
| w1 | 13,081 | 13,071 | 43.6 | 43.6 | 47.4 (21,108/s) |
| paper | 12,365 | 12,292 | 43.3 | 43.1 | 47.6 (21,016/s) |
Run-to-run spread: the paper xclbin re-run today gave 20,806/s (48.1 µs), so the end-to-end numbers vary by about 1 µs.
Final paper values (host loops `-r 50` over 57,344 images held in memory, 2,924,544 images): w1 21,657/s, w1.5 21,643/s, i.e. 46.2 µs end to end; paper xclbin 21,783/s. Reproduce with `fpga_builds/profile_card.sh` on cleopatra.

## Re-measured on manannan (2026-10-16; `measure_latency_v2.py`, `measure_power_v2.py` → `E2E4RAD/data/latency_v2.json`)
TF 2.21 on RTX PRO 4500 Blackwell (GPU 1); the C-sim is the hls4ml bridge .so (`g++ -O3`), single-threaded (not pinned) on 2× EPYC 9335; inputs are real cosmic test images.
| model | GPU b1 [µs] | GPU b512 [µs/img] | C-sim [µs] |
|---|---|---|---|
| Teacher | 3,483 ± 16 | 11.1 | — |
| paper Student | 7,827 ± 301 | 16.6 | 865 ± 19 |
| w1 (S) | 9,614 ± 22 | 23.7 | 6,381 ± 67 |
| w1.5 (L) | 9,657 ± 281 | 27.5 | 11,002 ± 28 |

Power, mean (std) [W]:
| | idle | Teacher | paper | w1 (S) | w1.5 (L) |
|---|---|---|---|---|---|
| GPU nvidia-smi (0.1 s, b512) | 34.4 (0.2) | 155.1 (15.7) | 50.7 (1.0) | 74.5 (2.0) | 85.1 (3.6) |
| CPU HSMP, both sockets (0.2 s) | 152.6 (9.6) | — | 198.5 (5.7) | 198.7 (0.5) | 198.7 (0.4) |
| FPGA xbutil (0.5 s) idle / kernel-active | — | — | 26.32 / 26.04 | 25.96 (0.09) / 26.42 (0.16) | 26.22 (0.07) / 26.80 (0.15) |
The FPGA active window is the 135 s kernel phase of a ~400 s run (the rest is file reading). The shared machine's CPU idle is noisy (±10 W), and FPGA dynamic power is only bounded (≲0.6 W). Energy per image: GPU 1.7 / 1.8 / 2.3 mJ (Teacher / S / L); FPGA ≈1.2 mJ total, dynamic ≲25 µJ.
