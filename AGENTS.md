# Repository Guidelines

## Project Structure & Module Organization

- Core C extension lives in `ruby_matrix.c` at the repo root.
- Build configuration is handled by `extconf.rb`, which generates the `Makefile`.
- Build artifacts include `ruby_matrix.bundle`, `ruby_matrix.o`, and other compiled outputs; treat these as generated files.

## Build, Test, and Development Commands

- `ruby extconf.rb` – generate a fresh `Makefile` for the Ruby C extension (preferred over editing `Makefile` directly).
- `make` – compile the extension, enabling OpenMP and OpenBLAS when available.
- `make clean` – remove compiled artifacts before rebuilding or changing toolchain settings.
- After building, validate in a host Ruby project or with a small script that exercises matrix operations and ReLU on sample data.

## Coding Style & Naming Conventions

- C code uses 4-space indentation, braces on the same line, and descriptive names (`Matrix`, `matrix_multiply`, `matrix_relu_grad`, etc.).
- Prefer clear, explicit error handling via `rb_raise` with actionable messages.
- Keep configuration changes in `extconf.rb` (OpenMP, OpenBLAS, include/library paths); do not hand-edit the generated `Makefile`.
- Avoid introducing one-letter variables in new code; keep naming consistent with existing functions and types.

## Testing Guidelines

- There is no standalone test suite in this repository; rely on the consuming Ruby project’s tests and targeted smoke scripts.
- When adding behavior, include a minimal Ruby script (e.g., under `test/` or `examples/` if created) that constructs small matrices and verifies key operations.
- Aim to keep new behavior covered by at least one fast, deterministic check that can run locally after `make`.

## Commit & Pull Request Guidelines

- Use concise, imperative commit messages (e.g., “Optimize float32 multiply path”, “Fix NEON detection on ARM”).
- Keep changes focused: separate performance tuning, API changes, and build-system adjustments into distinct commits when possible.
- In PR descriptions, summarize the change, note any performance impact or dependency changes (e.g., new `libomp`/OpenBLAS requirements), and describe how you validated the build.

## Security & Configuration Tips

- This extension depends on system libraries like OpenMP (`libomp`) and OpenBLAS; prefer configuration via `extconf.rb` and environment variables rather than hardcoded absolute paths.
- Avoid embedding machine-specific paths in committed files; keep paths generic and documented so the extension can build on similar environments.
