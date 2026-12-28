# Licenses

## The project's license

The code and documents of this repository are under AGPL-3.0-or-later: it
also covers use as a network service, and it accepts the most compatible
inputs (MIT, BSD, CC0, Apache-2.0, GPLv3...). "Or later" avoids being stuck
with one version. Compatibility runs one way: permissive content can enter
copyleft, never the reverse.

The weights of WPT models are under AGPL-3.0-or-later too. Each model folder
carries the license text (`LICENSE`), a `NOTICE` and a `CREDITS` naming
every text the model learned from with its credit, and a model card; the
weight files' headers name the licenses. A model's drafter is part of its
weights, under the same license.

Data built by WPT's tools (corpora and vocabularies) is under
AGPL-3.0-or-later too, by the same logic as code: every text is treated as
a dependency, and every allowed license permits AGPL use. The content of
each text inside keeps its own license wherever it is shared, with its
credit, notice and license text; the AGPL covers what WPT adds to it, the
format, the structure and everything the build puts around the content.

## Dependencies

Every package `uv.lock` and `packages/wpt-tokenizer/rust/Cargo.lock` can
install, with the license it declares, read from its metadata
(`License-Expression`, `License` or license classifiers) and, where those
are vague or missing, from its license files. All of them were checked for
the versions below. The required packages are compatible with
AGPL-3.0-or-later.

### Every install (the `dev` group: apps, libraries, tests)

| Package | Version | License | Note |
| --- | --- | --- | --- |
| anyio | 4.16.0 | MIT | through httpx, httpx2 and starlette |
| apsw | 3.54.1.0 | any OSI-approved license, at the user's choice (its metadata: any-OSI); its compiled part includes SQLite (public domain) | the depot's SQLite file and the sessions that record each of its changes (depot) |
| attrs | 26.1.0 | MIT | |
| boto3 | 1.43.113 | Apache-2.0 | |
| botocore | 1.43.113 | Apache-2.0 | |
| certifi | 2026.7.22 | MPL-2.0 | through requests |
| cffi | 2.1.1 | MIT-0 | through cryptography |
| charset-normalizer | 3.5.2 | MIT | through requests |
| click | 8.5.1 | BSD-3-Clause | through uvicorn |
| colorama | 0.4.6 | BSD-3-Clause | Windows only, through pytest |
| coverage | 7.17.2 | Apache-2.0 | tests, through pytest-testmon |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause | the gpu worker's certificate (wpt-worker), and tests through moto; its compiled part includes OpenSSL (Apache-2.0), statically linked |
| execnet | 2.1.2 | MIT | tests, through pytest-xdist |
| googleapis-common-protos | 1.75.5 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http |
| h11 | 0.16.0 | MIT | through httpcore, httpcore2 and uvicorn |
| httpcore | 1.0.9 | BSD-3-Clause | through httpx |
| httpcore2 | 2.18.3 | BSD-3-Clause | through httpx2 |
| httptools | 0.9.0 | MIT | the dock's service reads HTTP with it |
| httpx | 0.29.0 | BSD-3-Clause | the dock's command |
| httpx2 | 2.18.3 | BSD-3-Clause | the calls of WPT, the depot and the freight to the services |
| httpx2-jsfetch | 1.0 | BSD-3-Clause | through httpx2, in a browser only |
| idna | 3.20 | BSD-3-Clause | through requests |
| iniconfig | 2.3.1 | MIT | through pytest |
| jmespath | 1.1.0 | MIT | |
| jsonschema | 4.26.0 | MIT | |
| jsonschema-specifications | 2025.9.1 | MIT | |
| moto | 5.2.4 | Apache-2.0 | tests: answers the S3 test's requests inside the test process |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | |
| opentelemetry-api | 1.45.1 | Apache-2.0 | each command run's record and live view (wpt-telemetry) |
| opentelemetry-exporter-http-transport | 0.66b1 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http |
| opentelemetry-exporter-otlp-common | 0.66b1 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http |
| opentelemetry-exporter-otlp-proto-common | 1.45.1 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http |
| opentelemetry-exporter-otlp-proto-http | 1.45.1 | Apache-2.0 | sends the live view to an OpenTelemetry backend over OTLP/HTTP |
| opentelemetry-proto | 1.45.1 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http |
| opentelemetry-sdk | 1.45.1 | Apache-2.0 | |
| opentelemetry-semantic-conventions | 0.66b1 | Apache-2.0 | through opentelemetry-sdk |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | through pytest |
| pluggy | 1.6.0 | MIT | through pytest |
| protobuf | 7.36.2 | BSD-3-Clause | through opentelemetry-proto; its metadata says "3-Clause BSD License" |
| py-partiql-parser | 0.6.3 | MIT | tests, through moto |
| pyarrow | 26.0.0 | Apache-2.0 | |
| pycparser | 3.11 | BSD-3-Clause | tests, through moto (cffi) |
| pygments | 2.21.0 | BSD-2-Clause | through pytest |
| pyroaring | 1.2.0 | MIT; its compiled part includes CRoaring (Apache-2.0 OR MIT) | the sets of text numbers a snapshot holds (depot) |
| pytest | 9.1.1 | MIT | tests |
| pytest-testmon | 2.3.0 | MIT | tests: runs the ones a change touches (ci/tests.py); pinned, since ci/startup/child_files.py extends one of its internals |
| pytest-xdist | 3.8.0 | MIT | tests: runs them in parallel (ci/tests.py); pinned, since ci/startup/heavy_lanes.py extends one of its internals |
| python-dateutil | 2.9.0.post0 | Apache-2.0 AND BSD-3-Clause | newer code is also under Apache-2.0; all of it is under BSD-3-Clause |
| pyyaml | 6.0.3 | MIT | tests, through moto |
| referencing | 0.37.0 | MIT | |
| requests | 2.34.2 | Apache-2.0 | through opentelemetry-exporter-otlp-proto-http, and moto in tests |
| responses | 0.26.3 | Apache-2.0 | tests, through moto |
| rpds-py | 2026.9.1 | MIT | |
| s3transfer | 0.19.2 | Apache-2.0 | |
| safetensors | 0.8.0 | Apache-2.0 | |
| six | 1.17.0 | MIT | |
| starlette | 1.11.2 | BSD-3-Clause | the dock's service |
| truststore | 0.10.5 | MIT | through httpx2 |
| typing-extensions | 4.16.0 | PSF-2.0 | through opentelemetry; PyTorch needs it too |
| urllib3 | 2.8.0 | MIT | |
| uvicorn | 0.58.0 | BSD-3-Clause | the dock's service |
| werkzeug | 3.1.9 | BSD-3-Clause | tests, through moto |
| xmltodict | 1.0.4 | MIT | tests, through moto |

### PyTorch (one build per machine, picked by `scripts/setup.py`)

Every build declares Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND
BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT.

| Package | Version | Build |
| --- | --- | --- |
| torch | 2.14.1 | CPU, macOS |
| torch | 2.14.1+cpu | CPU, Linux and Windows |
| torch | 2.14.1+cu130 | NVIDIA (CUDA 13.0) |
| torch | 2.14.1+rocm7.2 | AMD (ROCm 7.2), Linux only |
| torch | 2.14.1+xpu | Intel GPU |

Two builds carry vendor libraries inside the PyTorch package itself, under
the vendor's terms rather than PyTorch's:

- the CUDA build on Windows: NVIDIA's CUDA runtime, cuBLAS, cuDNN, cuFFT,
  cuRAND, cuSOLVER, cuSPARSE, NVRTC, nvJitLink, CUPTI and NVTX libraries
  (on Linux they come as the separate packages listed below);
- the ROCm build: AMD's ROCm libraries (HIP, hipBLASLt, hipSPARSELt and
  others). PyTorch's license files do not cover them, and their terms have
  not been checked one by one.

### Every PyTorch build (its own dependencies)

| Package | Version | License | Note |
| --- | --- | --- | --- |
| filelock | 4.1.1 | MIT | |
| fsspec | 2026.9.0 | BSD-3-Clause | |
| jinja2 | 3.1.6 | BSD-3-Clause | |
| markupsafe | 3.0.4 | BSD-3-Clause | |
| mpmath | 1.3.0 | BSD-3-Clause | |
| networkx | 3.7 | BSD-3-Clause | |
| setuptools | 84.0.0 | MIT | |
| sympy | 1.14.0 | BSD-3-Clause | |

### CUDA build, Linux only

"NVIDIA proprietary" means `LicenseRef-NVIDIA-Proprietary` or NVIDIA's
license agreements (the CUDA Toolkit end user license agreement, the license
agreement for NVIDIA software development kits).

| Package | Version | License | Note |
| --- | --- | --- | --- |
| apache-tvm-ffi | 0.1.9 | Apache-2.0 | through tilelang; held below 0.1.10, whose later versions break tilelang 0.1.8 on Python 3.14 |
| cloudpickle | 3.1.2 | BSD-3-Clause | through tilelang |
| cuda-bindings | 13.4.3 | Apache-2.0 | Python below 3.15 |
| cuda-pathfinder | 1.8.3 | Apache-2.0 | Python below 3.15 |
| cuda-toolkit | 13.0.3.0 | none stated | holds only metadata listing the NVIDIA packages, no code |
| ml-dtypes | 0.6.0 | Apache-2.0 | through tilelang |
| nvidia-cublas | 13.1.1.3 | NVIDIA proprietary | |
| nvidia-cuda-cupti | 13.0.85 | NVIDIA proprietary | |
| nvidia-cuda-nvrtc | 13.0.88 | NVIDIA proprietary | |
| nvidia-cuda-runtime | 13.0.96 | NVIDIA proprietary | CUDA Toolkit license agreement, from its license file |
| nvidia-cudnn-cu13 | 9.24.0.43 | NVIDIA proprietary | software development kit agreement, from its license file |
| nvidia-cufft | 12.0.0.61 | NVIDIA proprietary | |
| nvidia-cufile | 1.15.1.6 | NVIDIA proprietary | |
| nvidia-curand | 10.4.0.35 | NVIDIA proprietary | |
| nvidia-cusolver | 12.0.4.66 | NVIDIA proprietary | |
| nvidia-cusparse | 12.6.3.3 | NVIDIA proprietary | |
| nvidia-cusparselt-cu13 | 0.8.1 | NVIDIA proprietary | |
| nvidia-nccl-cu13 | 2.30.7 | BSD-3-Clause | from its license file |
| nvidia-nvjitlink | 13.4.92 | NVIDIA proprietary | |
| nvidia-nvshmem-cu13 | 3.4.5 | NVIDIA proprietary | CUDA Toolkit license agreement, from its license file |
| nvidia-nvtx | 13.0.85 | Apache-2.0 | from its license file (its metadata also says proprietary) |
| psutil | 7.2.2 | BSD-3-Clause | through tilelang |
| tilelang | 0.1.8 | MIT | compiles the TileLang attention kernels; its compiled part bundles TVM (Apache-2.0) and the headers of CUTLASS (BSD-3-Clause) and Composable Kernel (MIT), whose license files the wheel does not carry |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | through tilelang |
| triton | 3.8.0 | MIT | Python below 3.15 |
| z3-solver | 4.15.4.0 | MIT | through tilelang |

### CUDA build, Windows only

| Package | Version | License | Note |
| --- | --- | --- | --- |
| triton-windows | 3.8.0.post29 | MIT | compiles the Triton attention, grouped expert, Attention Residuals, SiTU-GLU and fused output head and loss kernels. It bundles, with no license file of theirs, NVIDIA's GPU compiler `ptxas.exe` (NVIDIA proprietary, CUDA Toolkit license agreement) and the TinyCC C compiler (`tcc.exe`, `libtcc.dll`; LGPL-2.1-or-later) |

### ROCm build, Linux only

| Package | Version | License |
| --- | --- | --- |
| triton-rocm | 3.8.0 | MIT |

### Intel GPU build

"Intel EULA" is the Intel End User License Agreement for Developer Tools;
"Intel SSL" is the Intel Simplified Software License. Both are proprietary.

| Package | Version | License | Note |
| --- | --- | --- | --- |
| dpcpp-cpp-rt | 2026.1.0 | Intel EULA | |
| impi-rt | 2021.18.1 | Intel SSL | Linux x86-64 only |
| intel-cmplr-lib-rt | 2026.1.0 | Intel EULA | |
| intel-cmplr-lib-ur | 2026.1.0 | Intel EULA | |
| intel-cmplr-lic-rt | 2026.1.0 | Intel EULA | |
| intel-opencl-rt | 2026.1.0 | Intel EULA | |
| intel-openmp | 2026.1.0 | Intel EULA | |
| intel-pti | 1.0.1 | MIT | from its license file (its metadata also says proprietary) |
| intel-sycl-rt | 2026.1.0 | Intel EULA | |
| mkl | 2026.1.0 | Intel SSL | |
| oneccl | 2022.1.1 | Intel SSL | Linux x86-64 only |
| oneccl-devel | 2022.1.1 | Intel SSL | Linux x86-64 only |
| onemkl-license | 2026.1.0 | Intel SSL | |
| onemkl-sycl-blas | 2026.1.0 | Intel SSL | |
| onemkl-sycl-dft | 2026.1.0 | Intel SSL | |
| onemkl-sycl-lapack | 2026.1.0 | Intel SSL | |
| onemkl-sycl-rng | 2026.1.0 | Intel SSL | |
| onemkl-sycl-sparse | 2026.1.0 | Intel SSL | |
| pyelftools | 0.33 | public domain | |
| pyzes | 0.1.2 | MIT | Linux x86-64 only |
| tbb | 2023.1.0 | Intel SSL | |
| tcmlib | 1.5.0 | Intel SSL | |
| triton-xpu | 3.8.0 | MIT | from the PyTorch package index |
| umf | 1.1.0 | Apache-2.0 WITH LLVM-exception | |

### Rust crates of the tokenizer (`Cargo.lock`)

| Crate | Version | License |
| --- | --- | --- |
| heck | 0.5.0 | MIT OR Apache-2.0 |
| libc | 0.2.190 | MIT OR Apache-2.0 |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| portable-atomic | 1.15.0 | Apache-2.0 OR MIT |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| pyo3 | 0.29.3 | MIT OR Apache-2.0 |
| pyo3-build-config | 0.29.3 | MIT OR Apache-2.0 |
| pyo3-ffi | 0.29.3 | MIT OR Apache-2.0 |
| pyo3-macros | 0.29.3 | MIT OR Apache-2.0 |
| pyo3-macros-backend | 0.29.3 | MIT OR Apache-2.0 |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| syn | 2.0.119 | MIT OR Apache-2.0 |
| target-lexicon | 0.13.5 | Apache-2.0 WITH LLVM-exception |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |

### Tools that build and check WPT (not part of it)

They run unmodified next to WPT and are not linked into it.

| Tool | Version | License | Role |
| --- | --- | --- | --- |
| maturin | >=1.15,<2 | MIT OR Apache-2.0 | builds the tokenizer package |
| uv_build | >=0.13.0,<0.14.0 | MIT OR Apache-2.0 | builds the other packages |
| Rust toolchain | 1.98.0 | MIT OR Apache-2.0 | compiles the tokenizer |
| git | any | GPL-2.0-only | fetches the repositories of agentic tasks, checks commits |
| Docker Engine and its CLI | any | Apache-2.0 | builds the images and runs the containers of agentic training |
| Docker Desktop | any | proprietary (Docker Subscription Service Agreement) | runs Docker Engine on Windows and macOS (the way WPT uses Docker on Windows) |
| actions/checkout | v4 | MIT | CI |
| astral-sh/setup-uv | v6 | MIT | CI |

### The live view's backend (`deploy/otel-lgtm/`, not part of WPT)

`deploy/otel-lgtm/compose.yaml` runs Grafana's `grafana/otel-lgtm` image
next to WPT, unmodified, as a separate program that only receives data; WPT neither links nor
distributes it. Its license, from the image's own labels
(`org.opencontainers.image.licenses`), and those of what it bundles, at
the versions its Dockerfile pins for that release (GitHub's reading of
each project's `LICENSE` file at that tag):

| Part | Version | License |
| --- | --- | --- |
| grafana/otel-lgtm (the image's scripts and configuration) | 0.37.0 | Apache-2.0 |
| Grafana | v13.2.3 | AGPL-3.0 |
| Loki | v3.7.8 | AGPL-3.0 |
| Tempo | v3.1.0 | AGPL-3.0 |
| Pyroscope | v2.4.0 | AGPL-3.0 |
| Prometheus | v3.15.0 | Apache-2.0 |
| OpenTelemetry Collector | v0.162.0 | Apache-2.0 |
| OpenTelemetry eBPF Instrumentation | v0.14.0 | Apache-2.0 |
| Red Hat UBI 9 micro (the base image) | 9.8 | Red Hat's UBI terms (`com.redhat.license_terms`: https://www.redhat.com/en/about/red-hat-end-user-license-agreements#UBI) |

A new image version needs this table checked again.

### The machines' images (`deploy/manager/`, `deploy/gpu-worker/`, not part of WPT)

The wpt manager's image and the gpu worker's container run WPT's code from
the checkout on public images, unmodified, pinned by their digests; WPT neither links nor distributes them. The
manager's image also installs SkyPilot, a separate program its code runs
as a command, at a pinned version. A new digest or version needs this
table checked again.

| Part | Version | License | Role |
| --- | --- | --- | --- |
| python (Docker's official image, Debian trixie slim) | 3.14 | PSF-2.0 for Python; each Debian package its own license | the manager's base image |
| docker (Docker's official image, its `docker` command) | 29.9.2 | Apache-2.0 | the manager's `docker` command, for the sandboxes |
| git, rustup, build-essential (Debian packages) | trixie | as in "Tools that build and check WPT"; rustup MIT OR Apache-2.0; build-essential's compilers GPL-3.0-or-later | the repositories of agentic tasks and the tokenizer build |
| uv | 0.13.5 | MIT OR Apache-2.0 | installs the libraries, on the manager and on the gpu worker |
| SkyPilot (`skypilot[all]`, with the libraries it installs for every cloud it reaches) | 0.14.1 | Apache-2.0 for SkyPilot; each library its own license | the manager's `sky` command, which rents gpu workers, in an environment of its own on Python 3.13 (which uv installs, PSF-2.0) |
| pytorch/pytorch | 2.14.1, CUDA 13.0, cuDNN 9 | BSD-3-Clause for PyTorch; NVIDIA's CUDA and cuDNN under NVIDIA's license agreements, as in "CUDA build, Linux only" | the gpu worker's base image |

### Container images of agentic tasks (`data/images/`)

The `finish-tasks` and `finish-tasks-with-less-writing` training steps
run the model's
commands in containers built on each machine from the Dockerfiles in
`data/images/`. Locking an image
(`wpt agent lock-image`) records every package installed in it, with its
version and its licenses, in `licenses.json` next to the image's
`lock.json`. No limit applies to which licenses an image may hold: the
record says what is there, and it is not a list of allowed licenses. The
images run the tasks on the
machine that builds them, and WPT does not distribute them. What a tool
result shows of an image's files is context the model reads during an
attempt; the loss covers only the tokens the model wrote.

A package's licenses come from its `/usr/share/doc/<package>/copyright`
file. When that file is machine-readable (Debian's copyright format, which
starts with a `Format:` field), the record lists the licenses its
`License:` fields name. When it is not, the record holds the file's full
text instead. A package with no such
file in the image has a record with its version only.

### Distribution

WPT does not distribute any of these packages: installing a build downloads
them on the user's machine, under their own terms. Distributing WPT
together with them (a container image, an installer) needs its own license
check first, above all for the NVIDIA, Intel and AMD runtimes.

## What the corpus accepts

A corpus holds only texts a depot admitted. The licenses a depot accepts, the
rules every text follows and who decides are in
[wic-depot, docs/licenses.md](https://github.com/Workers-Intelligence-Commons/wic-depot/blob/main/docs/licenses.md).

## No distillation from another company's model

No output of another company's language model enters the data or the
training, including "synthetic" datasets whose human origin is not proven.
This covers text such a model produced: generated datasets, transcripts it
made, OCR it corrected, and conversations marked as synthetic. A
transcript enters when it carries an allowed license and no other
company's model generated it. Text read from scans by an OCR program, a
neural one included, with no rewriting or correction by a language model,
is not model output and is allowed.

It does not cover work that people published under an allowed license,
such as a repository's code, even when its authors used an AI assistant:
the license of the person who published it decides, and repositories are
not filtered for signs of such tools.

It does not cover work an AI assistant carries out on the data as a
person directs it, nor a text's tags, which an AI assistant may choose: what
enters the data is then what the person decided, or a tag that labels a
text and adds nothing to it. The assistant never judges: it chooses no
score by its own judgment and admits or refuses no text.

WPT's own models may be used in training, their output included: as the
reference a reward compares with, as a draft a person edits or confirms
([chat-format.md](chat-format.md), "Model drafts"), or as conversations
made of their attempts that passed their task's check. Every such use
says what the WPT model did, so it is open to review.

An AI assistant of another company may carry out work on the data that a
person directs: set the fields that person decided, run the program the
person chose, apply an edit the person described exactly, find texts and
show them for review, sum up what a text says, or choose a text's tags.
It writes no text into the data unless a person said exactly what to
write, and a person reviews what it wrote.
