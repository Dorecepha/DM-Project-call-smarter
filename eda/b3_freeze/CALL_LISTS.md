# call_list_<MODEL>.csv

The B3 freeze run (2026-11-29, strong PC) wrote `call_list_<MODEL>.csv` but they were not copied into this folder.
They were regenerated on 2026-11-30 with `evaluate` at commit `eb02d22` (A1–A4 merged; no change to preprocessing,
models or evaluation since the freeze) on the same `train.arff` / `test.arff` (SHA-256 `9d9812f2…` / `f5545ac9…` in
the Windows line-ending form, `machine.txt`).

Check: the same run also rewrote `results.csv` (every metric equal to the freeze, times aside), `business.csv`,
`lift_<MODEL>.csv` and `cost_<MODEL>.csv`, and those four kinds of file are identical to the frozen ones line for line
(ignoring CRLF line endings). The call lists come from the same predictions, so they are the freeze's call lists.
