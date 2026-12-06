# ICT and Optimization Module

## Overview and project contribution

This module is the Inter-Camera Tracking (ICT) association and optimization component of a four-member college MCMT mini project. My assigned contribution is camera-transition validation, tracklet association scoring, conflict-free global assignment, and synthetic demonstrations of those components and their API synchronization boundary.

The current code is an **association core with synthetic demonstrations**. It accepts records that already contain tracklet IDs, timestamps, camera IDs, and numeric feature vectors. It does not detect people, create tracklets from video, extract appearance features, or operate camera systems.

All demonstrations and tests use generated vectors, artificial timestamps, synthetic identifiers, and mock labels. They do not use real student identities, facial images, or CCTV data.

## Current folder structure

```text
ict_and_optimization/
├── config/
│   └── campus_topology.json
├── artifacts/
│   └── optimization/
│       ├── synthetic_mlp.onnx
│       └── optimization_summary.json
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── association/
│   │   ├── __init__.py
│   │   ├── topology_graph.py
│   │   ├── score_matrix.py
│   │   └── global_matcher.py
│   ├── demo/
│   │   ├── __init__.py
│   │   ├── synthetic_demo.py
│   │   ├── synthetic_network_demo.py
│   │   └── optimization_demo.py
│   ├── optimization/
│   │   ├── __init__.py
│   │   ├── synthetic_model.py
│   │   ├── model_export.py
│   │   ├── onnx_validation.py
│   │   ├── benchmark.py
│   │   └── build_engine.py
│   └── networking/
│       ├── __init__.py
│       ├── schemas.py
│       ├── api_client.py
│       ├── state_sync.py
│       └── mock_backend.py
└── tests/
    ├── test_topology_graph.py
    ├── test_score_matrix.py
    ├── test_global_matcher.py
    ├── test_synthetic_demo.py
    ├── test_networking_api.py
    ├── test_demo_networking_integration.py
    ├── test_synthetic_model.py
    ├── test_model_export.py
    ├── test_onnx_validation.py
    ├── test_benchmark.py
    ├── test_build_engine.py
    └── test_optimization_demo.py
```

The existing `.venv` environment is not shown in the source tree.

## Association and optimization components

### Topology validation

`src/association/topology_graph.py` loads schema-version-1 JSON into a directed NetworkX graph. It validates camera IDs, duplicate cameras and connections, connection endpoints, and finite non-negative transition limits. A directed transition is valid when its elapsed time falls inclusively between the edge's configured minimum and maximum. A missing directed edge is rejected.

`config/campus_topology.json` contains three camera IDs, location attributes, and six directed connections. Its transition limits are configuration values; the program does not measure travel times or establish that they represent real movement.

### Association scoring

`src/association/score_matrix.py` defines `ActiveIdentity` and `LocalTracklet` records and computes a matrix with one row per active identity and one column per local tracklet. It validates IDs, timestamps, feature-vector dimensions and values, and nonzero vector norms.

For each valid topology transition, the default score combines:

- **Visual cost:** normalized cosine distance `(1 - cosine_similarity) / 2`.
- **Temporal cost:** normalized distance from the midpoint of the edge's transition-time window.

The default weights are 0.7 visual and 0.3 temporal and are normalized to sum to one. Lower costs indicate a better candidate match. Invalid transitions receive infinity by default, which the matcher treats as forbidden.

The scoring API accepts feature vectors; it does not create them. Although the scoring docstring mentions OSNet embeddings, no OSNet model or feature extractor is implemented. The demos use short, hand-authored synthetic vectors.

### Global matching

`src/association/global_matcher.py` uses SciPy's `linear_sum_assignment` to make one-to-one assignments. Infinite costs and costs above the default `max_match_cost` of 0.75 are not eligible. Dummy rows and columns allow unmatched outcomes rather than forcing a match.

`GlobalIdAllocator` generates simulated IDs for unmatched tracklets, for example `GID_000003`. The caller must retain and reuse an allocator across calls when allocation state should persist. The demos create a local allocator to keep each example deterministic.

## Synthetic association demo

`src/demo/synthetic_demo.py` connects the topology loader, scoring function, and matcher. Its default batch has two synthetic active IDs and three mock tracklets. The third tracklet has an artificial timestamp outside the synthetic transition window, so it receives a new simulated ID. The demo is deterministic and prints a JSON-friendly summary; it does not read image or video data.

## Networking and state synchronization

The networking layer is separate from the association algorithms and uses the already listed HTTPX dependency.

- `src/networking/schemas.py` defines validated request and response dataclasses. It checks required fields, types, ID formats, non-negative state versions, unique tracklet IDs, and response consistency with the corresponding request. The schema requires synthetic batch IDs, `SYNTH_` tracklet IDs, `GID_` simulated IDs, and `mock-` labels.
- `src/networking/api_client.py` posts to `/v1/synthetic/association-batches` using HTTPX. It supports a configurable base URL and timeout, accepts an injected transport, and reports HTTP status, timeout, transport, malformed JSON, and response-validation failures as distinct errors. It does not retry requests automatically.
- `src/networking/state_sync.py` converts a successful synthetic demo result into the request schema and submits it through the client. It copies simulated assignments, optional costs, mock labels, unmatched IDs, and version metadata. It does not include feature vectors, images, or video.
- `src/networking/mock_backend.py` provides an in-process HTTPX `MockTransport` backend. It accepts a batch when the expected state version matches, advances the version on acceptance, and returns application-level rejections for duplicate accepted batch IDs or stale versions. It does not persist assignment records or start a web server.

### Provisional API contract

The request and response structures are provisional examples for testing only; no production backend contract has been supplied or connected.

A request contains `schema_version`, a `synthetic-...` `batch_id`, `expected_state_version`, assignment records, and `unmatched_global_ids`. Each assignment contains a synthetic tracklet ID, simulated global ID, optional finite match cost, and mock label.

An accepted response contains the batch ID, `status: "accepted"`, the incremented state version, accepted tracklet IDs, an empty rejected list, and a null error code. A rejected response uses `status: "rejected"`, identifies the rejected tracklets, and includes a mock rejection code such as `duplicate_batch` or `stale_state_version`.

## Synthetic demo-to-mock-API integration

`src/demo/synthetic_network_demo.py` is a terminal runner for the complete flow:

```text
synthetic demo result
        ↓
state_sync builds validated request
        ↓
HTTPX client sends request through MockTransport
        ↓
in-process mock backend accepts or rejects the batch and advances a version
        ↓
client validates and returns response
```

The runner prints the synthetic demo result, serialized request, and validated mock response as JSON. It uses a fixed synthetic batch ID and an in-process backend; it does not contact an external server.

## Libraries

- **NetworkX** stores the directed camera graph and transition limits.
- **NumPy** validates and normalizes feature vectors and represents cost matrices.
- **SciPy** solves the one-to-one linear assignment problem.
- **HTTPX** sends the provisional API request and supplies `MockTransport` for in-process tests.
- **TensorRT** appears conditionally in `requirements.txt` for Linux x86_64, but is not imported or used by the current module.

## Environment setup

From the module directory, activate the existing virtual environment:

```bash
cd ict_and_optimization
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead. If the environment needs to be recreated, the project dependencies can be installed from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

TensorRT is guarded by a Linux x86_64 platform marker and is not required for these CPU association and mock networking demonstrations. The tests use Python's standard-library `unittest` framework.

## Run the demos

Run the association-only synthetic demo:

```bash
python -m src.demo.synthetic_demo
```

Run the synthetic demo, transmit its result to the in-process mock API, and print the response:

```bash
python -m src.demo.synthetic_network_demo
```

## Run tests

Run the existing association, networking, and demo tests from the module directory using the original project environment:

```bash
for test_file in \
  test_topology_graph.py \
  test_score_matrix.py \
  test_global_matcher.py \
  test_synthetic_demo.py \
  test_networking_api.py \
  test_demo_networking_integration.py
do
  ./.venv/bin/python -m unittest discover -s tests -p "$test_file" -v || exit 1
done
```

Run only the complete demo-to-mock-API integration test file:

```bash
python -m unittest discover -s tests -p 'test_demo_networking_integration.py' -v
```

### Verified tests before Task A

The full suite was rerun using the module's `.venv` before this README update:

```text
Ran 46 tests
OK
```

These 46 passing tests comprise 24 topology, scoring, and matcher unit tests; 14 networking tests; 6 synthetic demo integration tests; and 2 end-to-end demo-to-mock-API integration tests. The Task A tests are run separately in `.venv-optimization` below because that environment does not contain the original module's SciPy and HTTPX dependencies.

## Limitations and remaining work

- The API schema is provisional and has not been agreed with or tested against a real backend.
- Networking has only been exercised through HTTPX's in-process mock transport. There is no live service, authentication, deployment configuration, or real backend integration.
- Demo and test records are synthetic. The module does not ingest CCTV, images, or video and does not identify or track real people.
- This is not a full detection or local tracking pipeline. Tracklets, timestamps, and feature vectors must be supplied by another component.
- Topology transition limits, cost weights, and match thresholds are configuration or implementation defaults, not calibrated operational values.
- State synchronization in the mock demonstrates version checks and duplicate rejection; it is not durable storage or a production identity-state service.
- No accelerated inference for a production model or TensorRT engine has been implemented. Task A's only inference measurements use its synthetic toy model; ONNX or TensorRT would not automatically accelerate the association or mock networking code.

Future work includes agreeing a versioned API contract with the project backend, implementing and testing a real adapter only after that contract exists, defining durable state and allocator ownership, and evaluating scoring and performance with appropriate synthetic or consent-based prerecorded test data. Any later ONNX/TensorRT work should target an actual upstream inference model and be benchmarked on supported hardware.

## Task A — Synthetic Hardware Optimization and Engine Building

Task A is an isolated demonstration of a general model optimization workflow. It uses a small deterministic toy network and generated numerical inputs only. It does not export, optimize, or build deployment engines for person detection, identification, re-identification, or surveillance models.

### Components

- `src/optimization/synthetic_model.py` defines a deterministic multilayer perceptron: 8 input values, one 16-unit fully connected hidden layer with ReLU, and 4 output values. Its weights and input batches are generated from fixed seeds. Inputs have shape `[batch_size, 8]`; outputs have shape `[batch_size, 4]`. CPU is supported; MPS is used only when PyTorch reports it available and inference succeeds.
- `src/optimization/model_export.py` exports that model as ONNX opset 18, with input `features`, output `scores`, and a dynamic batch dimension.
- `src/optimization/onnx_validation.py` separates ONNX structural validation (`onnx.checker`, graph signature and opset inspection) from numerical comparison. The comparison runs PyTorch and ONNX Runtime on CPU and reports maximum and mean absolute error plus an `allclose` result using `atol=1e-5` and `rtol=1e-4`.
- `src/optimization/benchmark.py` benchmarks PyTorch CPU and ONNX Runtime's explicitly selected `CPUExecutionProvider`. It reports warmup count, average and median call latency, and batch samples per second. If MPS is available, it also tries PyTorch MPS and synchronizes it around timed calls. It reports unavailable or failed backends with a reason. Measurements are local microbenchmarks and are not universal performance claims.
- `src/optimization/build_engine.py` reports platform capability and provides a safe `build_engine()` placeholder. On macOS it returns an unsupported result without importing TensorRT or checking CUDA. It never builds an engine, even when a capability check reports a supported environment; actual builder code and validation remain future work.
- `src/demo/optimization_demo.py` orchestrates model creation, deterministic input generation, ONNX export, structural and numerical checks, local benchmarks, and the TensorRT capability report. It writes generated files to `artifacts/optimization/` inside this module.

### Environment and current hardware status

Task A uses the separate `.venv-optimization` environment; the existing `.venv` is retained for the earlier tasks. The environment verified for this implementation uses Python 3.12.16, PyTorch 2.15.0, ONNX 1.23.2, ONNX Runtime 1.32.0, and pytest 9.2.0.

At implementation time, this Apple Silicon Mac reported `torch.backends.mps.is_built() == True` but `torch.backends.mps.is_available() == False`. The benchmark therefore reports PyTorch MPS as unavailable and does not run MPS inference. ONNX Runtime lists a CoreML provider in this environment, but this demo deliberately benchmarks and compares using CPU only; it makes no CoreML performance claim.

TensorRT engine construction is unsupported on this macOS/Apple Silicon machine. `build_engine.py` does not attempt an engine build. Future real engine-building work requires a compatible NVIDIA platform, driver, CUDA and TensorRT installation, and testing on the intended target hardware. The current TensorRT requirement marker in `requirements.txt` applies only to Linux x86_64; this Task A implementation does not change that file or install TensorRT.

### Run Task A

From the repository root, run the demo with the Task A environment:

```bash
ict_and_optimization/.venv-optimization/bin/python -m ict_and_optimization.src.demo.optimization_demo
```

The demo prints a JSON summary and saves `synthetic_mlp.onnx` and `optimization_summary.json` under `ict_and_optimization/artifacts/optimization/`. To use a different output directory or timing count, pass `--output-dir`, `--warmup-runs`, or `--measured-runs`.

Run only the Task A tests from the module directory in `.venv-optimization`:

```bash
.venv-optimization/bin/python -m pytest -v \
  tests/test_synthetic_model.py \
  tests/test_model_export.py \
  tests/test_onnx_validation.py \
  tests/test_benchmark.py \
  tests/test_build_engine.py \
  tests/test_optimization_demo.py
```

The export and inference workflow is local and synthetic. The demo does not download a model, access a network service, run on real-person data, or create a TensorRT engine. Structural validation checks model consistency; numerical comparison checks this toy model's outputs for the tested inputs, not general model accuracy.

Task A's tests passed **15/15** in `.venv-optimization`. Together with the 46 existing tests above, the verified project total is **61 tests passed**, run as two environment-appropriate groups. Running every test through `.venv-optimization` is not supported by its current package set because the pre-existing tests also require SciPy and HTTPX from `.venv`.
