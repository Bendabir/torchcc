# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-17

### Added

- Support PyTorch 2.16.
- Build wheels for CUDA 13.5.

## [0.2.1] - 2026-11-16

### Fixed

- Add missing `numpy` requirement. Importing TorchCC failed without it.

## [0.2.0] - 2026-11-16

The different improvements applied to 2D CCL represent a 2x to 4x improvements compared to the previous version. Of course, it depends on the dataset, the batch size, etc.

### Added

- Support 2D CCL with 4-connectivity on CUDA (HA4 algorithm).
- Support 3D CCL with 26-connectivity on CUDA (BUF algorithm).
- Add experimental build support for Windows (untested, no wheels yet).

### Changed

- Allow OpenCV 5 for CPU fallback (extras `opencv` and `opencv-headless`).
- Allow Connected Components 3D 4 for CPU fallback (extra `cc3d`).
- Move from Poetry to uv (with a lock file) and from `poetry-core` to setuptools.
- Use the PyTorch stable ABI. Wheels now work with PyTorch 2.10 or newer.
- Build one wheel per CUDA version (12.6, 12.8, 13.0, 13.2 and 13.4) and per Python version, like PyTorch. CUDA is provided by Nix in CI.
- Raise the minimum Python version to 3.11.
- Raise `ValueError` for negative connectivity on CUDA (it was a `TypeError`).
- Make `connectivity` a keyword-only argument of `ccl3d`, like in `ccl2d`.
- Make 2D CCL on CUDA up to 40% faster. It uses an extra buffer of 1 byte per pixel (about 20% more peak GPU memory).
- Make 2D CCL labels on CUDA unique per image, not across the batch.
- Read 2D input on CUDA without a copy when only its last dimension is contiguous (e.g. a channel slice `x[:, c]` or a crop). It makes such inputs up to 17% faster.
- Make 2D CCL on CUDA 3-12% faster with one less kernel launch per call.
- Make 2D CCL on CUDA 10-35% faster on most images, by joining neighbour blocks in shared memory first. Almost empty images can be up to 6% slower.

### Fixed

- Return an empty result for empty 2D input on CUDA, instead of leaving a CUDA error that made the next CUDA operation fail.
- Fix 2D CCL with 8-connectivity on CUDA for images taller than about one million rows (the launch failed).
- Return int32 labels on CPU (2D and 3D), like on CUDA. Labels above 255 wrapped around before.

### Removed

- Remove the batch size limit of 2D CCL on CUDA. The limit now applies to one image (2^31 - 1 pixels).
- Wheels for older PyTorch and CUDA versions (CUDA < 12.6).

## [0.1.0] - 2024-10-08

### Added

- Support 2D CCL (8-connectivity) on CUDA (using BUF algorithm).
- Support 2D and 3D CCL on CPU through third-party libraries (all connectivities).

[Unreleased]: https://github.com/bendabir/torchcc/compare/0.2.2...main
[0.2.2]: https://github.com/bendabir/torchcc/compare/0.2.1...0.2.2
[0.2.1]: https://github.com/bendabir/torchcc/compare/0.2.0...0.2.1
[0.2.0]: https://github.com/bendabir/torchcc/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/bendabir/torchcc/tree/0.1.0
