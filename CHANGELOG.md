# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-05-10

### Added
- Docker image and a published container entry point.
- Continuous integration across Python 3.10, 3.11 and 3.12 (lint, format
  check and tests).
- Expanded documentation and usage examples.

### Changed
- Hardened packaging metadata and pinned the supported Python versions.

## [0.1.0] - 2026-05-07

### Added
- `run` command: wait for a free GPU, claim it with a cooperative lock, set
  `CUDA_VISIBLE_DEVICES`, and exec the wrapped command.
- `wait` command: block until a GPU is free and print the chosen index.
- `status` command: list visible GPUs with free memory and utilization, with
  optional JSON output.
- Filters for memory, utilization and explicit index include/exclude.
- Advisory per-device file locks to avoid two runs grabbing the same card.

[0.2.0]: https://github.com/jmweb-org/gpu-gate/releases/tag/v0.2.0
[0.1.0]: https://github.com/jmweb-org/gpu-gate/releases/tag/v0.1.0
