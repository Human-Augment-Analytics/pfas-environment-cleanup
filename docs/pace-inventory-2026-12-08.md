# PACE inventory, December 8, 2026

These are user-confirmed findings, not fabricated raw terminal output. Raw
inventory output was not available in this checkout. No allocation was launched.

| CPU software | Confirmed module stack |
| --- | --- |
| QE 7.3 | gcc/12.3.0, openmpi/4.1.5, quantum-espresso/7.3 |
| ORCA 6.0.1 serial | orca/6.0.1 |
| CP2K 2024.1 | gcc/12.3.0, openmpi/4.1.5, cp2k/2024.1 |

PACE recommends loading nvhpc and hpcx before ORCA for parallel execution;
exact versions remain unverified. Do not substitute this recommendation for
an engine-specific parallel smoke test. ORCA must run as one driver process.

xTB, CREST, CENSO and PySCF were not found in this module inventory. Miniforge
is available as miniforge/24.3.0-0. Apptainer was absent from the login node PATH;
compute nodes may differ. Neither executable paths nor module initialization
paths have been verified. A failed login-node probe says nothing definitive
about compute-node availability. Run optional probes within an appropriate
existing allocation when necessary.

Reference-only GPU capabilities: QE 7.1 CUDA uses a PACE-maintained Apptainer
image exposed by its module; CP2K 2025.1 CUDA is also available. GPU execution
is outside this iteration. Existing CPU workflows remain unchanged.

`containers/pace.toml` records intended configuration. It uses familiar dashboard
keys (`modules`, `module_init`, `version`) but deliberately lacks the verified
executable paths, smoke evidence and operation declarations needed by the
dashboard runtime loader. It is a standalone reference, not a drop-in dashboard
runtime configuration. Dependencies actually loaded must be observed at runtime.
