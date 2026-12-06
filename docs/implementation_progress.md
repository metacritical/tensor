# TensorRB implementation progress

## Phase 1: correctness baseline

Implemented in the working tree; no commit/release made.

### Changes

- Same-dtype conversions preserve data and return independent storage.
- N-D elementwise results retain shape, binary operands require exact shape/dtype; matrix-only operations reject unsupported ranks.
- `relu` now returns a copy; `relu!` mutates. Frozen mutation and reinitialization reject.
- TypedData validates payload types and reports native size; external malloc/calloc storage is registered through Ruby GC memory accounting.
- Shared allocation validation bounds shape products/bytes and rank (1–64 positive dimensions currently).
- Initialization commits only after successful parsing/allocation; dup/clone copy data and shape independently.
- Constructors wrap storage before potentially raising Ruby conversions/blocks. Bounded scratch arrays avoid temporary malloc leaks.
- Integer reads return Integer and integer casts reject non-finite/out-of-range values. `dtype` and `ndim` added.
- Cross-entropy checks labels/probabilities before OpenMP. Native reduction has no Ruby calls. Legacy probability-input/logit-gradient and clipped-loss semantics are explicit in README.
- Portable build controls added; machine-native instruction generation opt-in.

### Verification

31 test groups: 14 original, 10 numerical regressions, 7 lifecycle (including small GC-stress checks).

| Ruby / configuration | Result |
| --- | --- |
| 3.4.8, Accelerate + OpenMP + ANE | All 31 pass; ANE runtime true and numerical test passes |
| 3.4.8, portable CPU / no OpenMP / no ANE | All 31 pass; backend portable, ANE false |
| 3.4.8, four OpenMP threads | All 17 regression/lifecycle groups pass |
| 3.2.2, portable CPU / no OpenMP / no ANE | All 31 pass |
| Workspace build, Ruby 3.4.8 default configuration | All 31 pass |

Fresh source-copy build directories and their configure/build logs:

- `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-accelerated-20261202-84112-wihotr`
- `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-portable-20261202-84112-1yw15l`
- `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-ruby32-20261202-84358-4bebh5`

Paths are local evidence, not configuration dependencies. Workspace logs are `/tmp/tensor-rb-workspace-{configure,build}.log`. The workspace bundle was rebuilt with Ruby 3.4.8, not the unsupported system Ruby 2.6. Use matching Ruby to load it.

Read-only review checked ownership and alignment; native reduction now copies byte-buffer labels into aligned local integers. Static quality delta has no gating regressions; reflective standalone test discovery is not understood by its dead-code checker. Call-graph test gate does not adequately map Ruby C registrations: actual suite execution, not its empty test set, is the verification evidence.

No sanitizer, Linux OpenBLAS, CUDA, MLX, Windows, or Ruby 3.0 run is claimed. GVL remains held and ANE remains experimental. Current Matrix alias conflict is not yet changed in phase 1.

## Phase 2: API separation

Implemented and verified:

- Native initialization no longer defines top-level `Matrix`; requiring Tensor alone leaves standard-library namespaces alone.
- Optional `require "tensor/matrix"` exposes `Tensor::Matrix` and `Tensor::Vector` as aliases of the actual standard gem classes. This is a pure-Ruby semantic baseline, NOT accelerated Matrix implementations.
- Explicit `from_matrix(..., dtype:)` / `from_vector(..., dtype:)` and rank-checked `to_matrix` / `to_vector` copy data. Rational conversion to floating storage is explicit; Complex and empty native conversions reject for now.
- Matrix gem dependency `~> 0.4.3` records the compatibility baseline. No standard classes are monkey-patched. README documents migration and fresh-process requirement for old native binaries.
- Loader rethrows unrelated native dependency load errors rather than indiscriminately falling back.
- Five new interop groups pass, including clean-process require orders, namespace identity, exact-number behavior, conversion independence and rejection boundaries.
- All 36 groups pass on workspace Ruby 3.4.8 accelerated/ANE build and fresh Ruby 3.2.2 portable build.
- Fresh portable build: `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-phase2-portable-20261202-86781-k0mwym`. Temporary gem package includes `lib/tensor/matrix.rb`; not installed or published. Packaging initially flagged source readability, then new source file permissions were normalized to 0644.
- Standalone interop runner also passes with only `-I.` (adds its own lib path).

## Next: phase 3

Advance the N-D array foundation in increments: make canonical shape/numel authoritative; then introduce shared storage, persistent strides/offset and explicit view behavior before broadening broadcasting/reductions. Standard Matrix aliases preserve compatibility now, but native Matrix acceleration, full tensor API, MLX/CUDA and ML facilities remain unfinished.


## Phase 3a: canonical shape and copy reshaping

- Removed native flattened rows/columns caches. Checked `count` and `dims` are authoritative; elementwise loops traverse count regardless of rank, and rank-2 kernels access canonical dimensions only after validation.
- `row_count` / `column_count` now reject non-matrix ranks. Use `shape`, `size`, `ndim` instead.
- Added `reshape(*dims)` / `reshape([dims])` with one optional `-1` inference marker and checked count preservation. Added `flatten`. Both explicitly allocate independent C-order copies for all four storage dtypes; no view semantics yet.
- Six new array foundation groups cover metadata, N-D values, unchanged rank-2 numerical behavior, inference/rejection and copying.
- All 42 groups pass on rebuilt workspace Ruby 3.4.8 accelerated/ANE and fresh serial portable Ruby 3.4.8. Six array groups also pass with four OpenMP threads.
- Portable evidence: `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-phase3-shape-20261202-93322-m3ipr7`; workspace configure/build logs `/tmp/tensor-rb-phase3-{configure,build}.log`.
- Read-only review found no missing rank guard or stale-count path; follow-up added early reshape arity validation and explicit source GC guard. Static quality review has no gating regressions. Shape-parser complexity remains a small refactoring opportunity; tests exercise its branches.

Next phase-3 increment: shared storage lifetime and persistent strides, with explicit view mutability rules and stride-aware kernels before exposing shared views. Scalars/empty shapes, broadcasting and reductions are still pending. No backend integration or ML completion is implied.


## Phase 3b: shared storage and read-only views

- Native storage is reference-counted and tracked once under the GVL. Each tensor has its own shape, element strides, offset, and cached C-contiguity. The backing buffer is released when the final descriptor goes away.
- `permute(*axes)` / `permute([axes])` and `slice(axis:, start:, length:)` return read-only shared views. Source updates are observable, nested views survive source GC/reinitialization, and direct mutation through a view is rejected. `strides`, `view?`, and `contiguous?` expose layout; reshape/flatten/transpose remain copies.
- Scalar reads, conversion and duplication use logical order. Legacy compute kernels materialize strided or offset operands deliberately; contiguous copies use a bulk copy. Tensor indices and loss labels now require actual Integers, and assignment rechecks writeability after value conversion.
- All 52 test groups pass on Ruby 3.4.8 with ANE required, and in a fresh portable serial build (no BLAS, OpenMP, or ANE). The ten new view groups also pass with four OpenMP threads. Cases include nested offsets, GC/reinitialize lifetimes, dense-copy independence, compute on views, and callback-sensitive assignment.
- Fresh portable build evidence: `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-views-portable-20261202-27945-icj8yu`.

Next phase-3 increment: distinguish uninitialized tensors from rank-zero scalars, add checked zero-sized shape behavior, then broadcasting and axis-aware reductions with explicit dtype/empty semantics. No zero-copy GPU execution or writable views are claimed.

## Phase 3c/d: scalar and empty tensors, broadcasting, and reductions

- Initialized rank-zero tensors have one element; `item` extracts any single-element tensor. Empty tensors preserve explicit dimensions and have zero strides; their storage has no addressable elements. Ruby Matrix/Vector empty shapes round-trip. CPU matmul handles zero inner dimensions, explicit ANE rejects empty shapes, and the existing loss rejects empty batches/class axes.
- Native trailing-axis broadcasting supports `+`, `-`, `*`, `/` and named aliases on float tensors, with float64 promotion across float dtypes and real Ruby right-hand scalars preserving the tensor dtype. The kernels index offset/strided views directly. Matrix multiplication remains separate (`matmul`, legacy `multiply`).
- `sum`, `mean`, `min`, `max` support all/single/multiple axes, negative axes, and `keepdims`. Sum/mean are float64; min/max retain dtype. Empty-group and NaN semantics are specified in the README.
- All 66 test groups passed on Ruby 3.4.8 with ANE required and on a fresh serial portable build. An additional 512×128 deterministic broadcast and axis-reduction check passed at four OpenMP threads, exceeding both parallel execution thresholds.
- Portable build and logs: `/var/folders/v6/lmp2f1ws4jl76bjbhzm0tcwm0000gn/T/tensor-rb-broadcast-portable-20261206-66076-2vyriz`.

This completes the initial array foundation, not full NumPy parity. Writable views, general slicing, broader dtype/operator support, and additional numerical routines are not implemented. Next: investigate and test the accelerated backend proof of concept; no MLX or CUDA support claimed yet.


## Ruby-first public API and project website

- `Tensor[...]` follows Ruby's Array literal construction rules. Added `array`, `scalar`, `ones`, `full`, `eye`, and `arange`; `zeros` accepts positional shape as well as the original keyword. Symbols and strings work for dtype input; the `dtype` getter still returns strings. `astype`, `t`, and `length` are aliases; `each`, `first`, `empty?`, bounded `inspect`, and numeric scalar coercion provide familiar Ruby behavior.
- Reductions now return a Ruby number when the result is rank zero; `as: :tensor` preserves the prior explicit scalar tensor behavior. `item` still enforces exactly one element; `first` is normal Enumerable behavior and never silently substitutes for `item`.
- Built a responsive static overview and searchable API reference in `docs/`. Verified anchors/assets, JavaScript syntax, code examples against the native build, and browser search/filter behavior. Inspected desktop and mobile renders. Source target is `metacritical/tensor`; GitHub Pages is not deployed. Local preview and account-domain/custom-domain instructions are in `docs/hosting.md`.
- All 72 test groups pass in the updated Ruby 3.4.8 accelerated build with ANE required and in the final fresh portable build. The gemspec includes the new Ruby API adapter. Packaging with the current shell Ruby cannot finish because its OpenSSL bundle points at a missing system `libssl.3.dylib`; no host dependency or published gem was modified.

Next roadmap item remains the optional accelerated backend proof of concept.

## Public Metal backend and Ruby device API

- `Tensor.devices`, `Tensor.device_available?`, `Tensor.device`, and fiber-local `Tensor.with_device` expose execution selection. `matmul(device:)` overrides the scope; legacy `backend:` and `multiply` still work. Unavailable explicit devices raise with no fallback.
- The optional Objective-C bridge uses public MPSMatrixMultiplication on the system Metal device, validates buffer bounds, encodes and commits a command, waits for completed status, and only then copies the result back. It has no CPU substitute. Float32 rank-two matmul only; storage remains CPU-owned. ANE and Accelerate remain separate paths.
- Verified on Apple M2 Pro, macOS 26.6.2, Ruby 3.4.8, with both `TENSOR_REQUIRE_METAL=1` and `TENSOR_REQUIRE_ANE=1`. All 76 groups passed (device suite includes rectangular strided and offset inputs agreeing with CPU). All groups also passed in a serial portable build with all accelerators disabled; only `:cpu` is advertised.
- MLX-C is not installed via the normal host package/include/pkg-config paths. Direct MPS needs only system frameworks; MLX-C is a separate optional dependency and runtime, not enabled by Metal. No MLX-C or CUDA support is claimed.

## Numerical, training, and integration completion

- The optional lexical Matrix refinement runs finite Float-only standard Matrix products in native float64 CPU matmul. Integer, rational, complex, nonfinite, empty, and incompatible operands keep their stdlib path. Vector is unchanged.
- CPU linear algebra includes solve, inverse, determinant, and Cholesky; Accelerate builds additionally provide reduced QR and SVD. Portable build tests confirm the documented unsupported error for QR/SVD and verify the portable pivoted solve. LAPACK's legacy macOS interface continues to emit SDK deprecation warnings.
- Seeded uniform/normal factories and bounded numeric `.npy` and safetensors operations are opt-in. Verified Ruby-to-Python and Python-to-Ruby array and weight exchange with NumPy 2.5.1 and safetensors 0.8.0. There is no serialized graph, pickle, or ONNX support.
- Stable logits cross-entropy, opt-in reverse-mode differentiation, Linear and SGD, and named-weight state snapshots are covered by finite-difference, extreme logits, checkpoint validation and deterministic training tests.
- Final verification: 109 test groups in 17 standalone suites passed on Ruby 3.4.8, both with Metal and ANE required and in a fresh portable build with BLAS, OpenMP, ANE, and Metal disabled. The checked gem archive also compiled from its extracted sources and loaded in portable mode. No changes were pushed or distributed.
- See [backend notes](backend_notes.md) for CPU-versus-Metal timings, MLX-C evaluation, GVL tradeoffs and the Spinel require-gate result.

## NumPy-informed N-D API and learning site

- Compared the upstream NumPy reference and user guide with the installed Ruby Array and standard Matrix/Vector surface; the method ledger lists matching and conflicting contracts. The actual stdlib Matrix and Vector are still available with their original API via the adapter.
- Added integer shape shorthand, coordinate generation, `linspace`, like constructors, stack/concatenate and axis reshaping, collection helpers, native unary math and stable variance/stddev, CPU broadcast batch matmul, basic matrix/Vector helpers, and original tutorials including a held-out classifier and leak-free standardization.
- Added `include/tensor_api.h` and an independent MRI client example. It loads a versioned function table rather than linking directly to an extension file, copies strided tensors in logical C order, and does not expose internal pointers. The example and smoke test use MRI 3.3+'s extension symbol resolver.
- Verified all 23 standalone suites under Ruby 3.4.8 on Apple M2 Pro with Metal and ANE required, and on a fresh accelerator-free build. This includes the independent native extension client and the tutorial output checks. No full Array, Matrix, NumPy or scikit-learn parity is claimed.

### Indexing and compatibility follow-up

- Rank-one scalar reads return nil outside the vector. Range and start/length reads return independent Tensor copies. `at`, `last`, `fetch_values`, and bounded Range support in `values_at` cover common Array idioms without allowing resize or changing higher-rank full coordinate rules.
- Native `select_axis` shares a view and reduces rank; native `gather` copies and preserves rank and order. `rotate` uses Ruby direction and takes an axis; `move_axis` and `swap_axes` share read-only views. NumPy 2.5.1 agreed on seeded rank-four strided data. `cumsum` and `cumprod` use float64 for axis or flat scans.
- Matrix predicates, approximate algebraic rank and 3-D vector cross product have targeted finite, empty, strided and standard Ruby parity checks. The reflected compatibility ledger lists overlap names, not a claim of semantic compatibility.
- All 25 standalone suites passed on independent accelerated and portable builds, including the C consumer and twelve tutorial chapters. The update to Pages is documentation-only; unreleased implementation is still local.

### Comparison, selection, and reproducible evaluation follow-up

- Named numeric comparison methods add trailing-axis broadcasting into immutable, byte-backed `Tensor::Mask`. Boolean logic and `Tensor.where` are explicit; Ruby `==`, implicit truthiness, dtype storage, and C ABI are unchanged.
- Native `argmin`/`argmax` produce Ruby Integer indices (bounded nested arrays for axis results). First ties and first NaN match NumPy; arbitrary empty groups raise and truly empty outputs retain the representable nested-array prefix.
- Python NumPy 2.5.1 cross-checked mask comparison, three-input selection, and extrema on strided mixed-dtype data. All 28 suites passed on independent accelerated and accelerator-free builds. The two new lessons were also parsed from the HTML and run verbatim with assertions for output and disjoint split indices.
- The comparisons and reproducible evaluation chapters extend the public development reference, not the existing RubyGems package or the public source branch.

### Ruby collection conventions and conversions

- Reviewed core and opt-in entry points against Ruby's Range, Array, Enumerable, Matrix, conversion, block and scoped-resource conventions. [Tensors and Ruby Collections](tensors-and-collections.html) and [Integrations and File Formats](integrations.html) explain preferred forms, conversions and semantic differences.
- Verified bracket Range construction and chained numeric `step`, shape-aware `build`, rank-one positional `slice`, and Ruby block/initial/count reduction calls. Keyword-native reductions, Matrix name/operator boundaries and the MRI C ABI remain compatible.
- Clean accelerated and portable builds passed all 29 suites. The 14 tutorial blocks also ran from the HTML against an isolated build of the updated 0.3.0 gem.
