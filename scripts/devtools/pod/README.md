<!--
Copyright 2026 The ExecuTorch-Spyre Authors.
Licensed under the Apache License, Version 2.0.
-->

# Devtools device checks (pod)

These scripts rerun the device checks for the ExecuTorch devtools support (issue #2, M2–M4)
on a Spyre pod. Each check prints one `CHECK <name>: PASS|FAIL <detail>` line.

| File | Role | Runs where |
|---|---|---|
| [`devtools_pod.yaml`](devtools_pod.yaml) | Sleep pod with one Spyre device and the `FLEX_DEVICE=PF` guardrails | applied from the laptop |
| [`prep.sh`](prep.sh) | Applies the pod and copies the repo (`git archive HEAD`) to `/tmp/work/es` | laptop (VPN + `oc login`) |
| [`run_checks.sh`](run_checks.sh) | Sets up the environment, builds the devtools runtime, runs the checks | in the pod |

## Run

```bash
bash scripts/devtools/pod/prep.sh          # prints the commands below
oc exec -n spyre-test1 spyre-devtools-checks -- \
  bash -c 'nohup bash /tmp/work/run_checks.sh > /tmp/work/checks.log 2>&1 < /dev/null &'
oc exec -n spyre-test1 spyre-devtools-checks -- grep -a "^CHECK\|^=== checks EXIT" /tmp/work/checks.log
oc cp spyre-test1/spyre-devtools-checks:/tmp/work/checks.log ./checks.pod.log
oc delete pod spyre-devtools-checks -n spyre-test1   # frees the device
```

The first run builds ExecuTorch and the runner with `SPYRE_DEVTOOLS=1`, which takes about
15–25 minutes. To rerun on the same pod with the build reused, pass `SKIP_BUILD=1`. Always
launch detached: `oc exec` connections drop after a few minutes over the VPN.

## Checks

| Check | What it verifies |
|---|---|
| `setup.overlay` | ExecuTorch (AOT) imports, installed `--no-deps` so the image's torch stays as is |
| `setup.build` | `build_device_runtime.sh` with `SPYRE_DEVTOOLS=1` reports `DEVICE RUNTIME READY` |
| `M2.etdump` | Mixed model (CPU `sin` between two delegates): two Spyre `DELEGATE_CALL`s and the CPU op in the ETDump |
| `M3.phases` | `h2d`, `alloc`, `launch_submit`, `device_sync`, `d2h` rows present and linked to source ops |
| `M3.default_no_kernel_rows` | A default run logs no per-kernel rows |
| `M3.sync_each_kernel` | With `EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1`, every forward logs its kernels in launch order ([`check_kernel_events.py`](../check_kernel_events.py)) |
| `M3.buckets` | Bucketed MLP (`--buckets 1,4`): `b0/k0` for batch 1, `b1/k0` for batch 4, matching `bucket` metadata, `MATCH: pass` |
| `M4.numeric_gap` | Linear at `--debug_level outputs`: `max_abs_error()` equals the runner's `max_abs_err` |
| `eval.tap_partition.{allowlist,fallbacklist}` | `intermediate_output_tap` vs. untapped partitioning ([`tap_partition.py`](../eval/tap_partition.py)); reported, not gated |
| `eval.bundled.{linear,mixed,bucketed}` | `spyre_coverage_runner --bundled` (BundledProgram, ExecuTorch's verifier) agrees with the manifest MATCH; for a bucketed `.pte` only the largest bucket is comparable |
| `example.devtools_demo` | [`examples/mlp/devtools_demo.sh`](../../../examples/mlp/devtools_demo.sh) end to end |

Two checks are not here, because no model runs them on a device today. Multi-kernel ordering
within one delegate needs a payload with only device-resident inter-kernel edges (see #12).
Per-kernel intermediates are tracked in #10.

## Known pod quirks the script handles

- `/etc/profile.d/ibm-aiu-setup.sh` hangs in a non-login shell unless `pybind11_DIR` is preset.
  It must still be sourced, because it does device discovery.
- The image has no `executorch`. It is installed into an overlay with `--no-deps` and binary
  wheels only; a source build of `ruamel.yaml.clib` fails.
- The SDK venv is `/home/senuser/.venv` on the current image and was
  `/home/senuser/torch-spyre/.venv` on older ones. The script tries both.
