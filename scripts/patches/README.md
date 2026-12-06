<!--
Copyright 2026 The ExecuTorch-Spyre Authors.
Licensed under the Apache License, Version 2.0.
-->

# ExecuTorch backports

`scripts/build_device_runtime.sh` applies `executorch-<ET_TAG>-*.patch` to the
cloned ExecuTorch source when `SPYRE_DEVTOOLS=1`. The default build is
unpatched. Each patch is an unmodified upstream commit that is not yet in the
pinned release. Drop it when the pin moves past that commit.

| Patch | Upstream | Why |
|---|---|---|
| `executorch-v1.5.1-etdump-fp16.patch` | pytorch/executorch@6e4690c (#26009) | The v1.5.1 ETDump writer has no `Half` case, so logging an fp16 tensor (every Spyre output at `--debug_level outputs`) writes an ETDump that `flatc` and the Inspector cannot decode ("string contains non-utf8 bytes"). |

The script applies each patch once and recognizes it as already applied on a
reused source tree. A patch that neither applies nor is present fails the
build. The patch set is part of the ExecuTorch install's mode marker
(`.spyre_devtools`), so adding a patch rebuilds an install made without it.
