<div align="center">

# Faiss for HCU

</div>

## Open Source Attribution

This repository is based on the official [Faiss](https://github.com/facebookresearch/faiss)
project and contains HCU/ROCm adaptations maintained by Hygon Information
Technology Co., Ltd.

- Direct upstream: [Faiss](https://github.com/facebookresearch/faiss)
- Upstream tag: `v1.9.0`
- Upstream baseline commit: `d243e628880676332263347817b3fe7f474b8b5b`
- Third-party inventory: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- License: MIT
- Upstream-derived historical reference: [README_ORIGIN.md](README_ORIGIN.md)

## Modification Scope

The changes adapt Faiss GPU build and runtime support for HCU/ROCm
environments. Unless explicitly stated otherwise, upstream-originated files
remain governed by their inherited license terms.

Modified by Hygon Information Technology Co., Ltd.

## Build and Installation

### Package Availability

The prebuilt packages described in the upstream documentation target CPU or
NVIDIA CUDA environments. An HCU package is not provided for direct
installation from PyPI or the upstream package channels.

HCU users must compile Faiss from source first. Direct installation commands
such as `pip install faiss` or `pip install faiss-gpu` are not supported for
HCU. After a successful HCU build, the locally generated wheel may be
installed.

### Build from Source

- HCU/ROCm: follow [HCU_INSTALL.md](HCU_INSTALL.md) for prerequisites, hipify,
  CMake configuration, compilation, wheel generation, installation, and tests.
- Other supported configurations: see the upstream-oriented
  [INSTALL.md](INSTALL.md).

## Testing

The HCU test commands are documented in
[HCU_INSTALL.md](HCU_INSTALL.md). The upstream test and example commands are
documented in [INSTALL.md](INSTALL.md).

## References

- [Upstream Faiss](https://github.com/facebookresearch/faiss)
- [Upstream documentation](https://faiss.ai/)
- [Upstream-derived historical reference](README_ORIGIN.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## License

Faiss is distributed under the MIT License. See [LICENSE](LICENSE).

Additional modifications are Copyright 2026 Hygon Information Technology Co.,
Ltd.
