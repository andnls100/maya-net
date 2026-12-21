# Building Maya on an NVIDIA L20 (x86-64, CUDA 12.8)

The exact commands used to build the engine and the vision engine on this machine
(RTX L20, compute capability 8.9 / `sm_89`, CUDA 12.8 at `/root/private_data/cuda-12.8`,
GNU 13.3.0, Ubuntu x86_64). Configure and build are driven with the CMake and Ninja
binaries from the venv (`setup.sh` installs them there).

## Engine (`build/`)

Configure:

```bash
.venv/bin/cmake -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja \
  -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_COMPILER=/root/private_data/cuda-12.8/bin/nvcc \
  -DCUDAToolkit_ROOT=/root/private_data/cuda-12.8 \
  -DMAYA_GGML_DIR=$PWD/third_party/llama.cpp
```

Build (the engine target used here is `maya-nemochonk`; 44 jobs):

```bash
.venv/bin/cmake --build build --target maya-nemochonk -j 44
```

Notes from the configure step:

- `MAYA_BUILD_TESTS=OFF` - the C++ test targets are not registered or run on this machine.
- `MAYA_NATIVE_EXPERTS=ON` - expert-arena kernels are built for the native CUDA arch.
- ggml baseline: version 0.24.0, commit `83f43b71` (third_party/llama.cpp).
- CPU backend variant is built with `-march=native`.
- ccache is not installed; the configure step warns about it (`GGML_CCACHE=OFF` silences it).
- The expert-arena load test is not registered because `pack/full/experts.bin` is absent.

## Vision engine (`build-vision/`)

Configure:

```bash
.venv/bin/cmake -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja \
  -S tools/vision -B build-vision \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR=$PWD/third_party/llama.cpp \
  -DMAYA_VISION_CUDA=ON -DMAYA_VISION_HIP=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/root/private_data/cuda-12.8/bin/nvcc \
  -DCUDAToolkit_ROOT=/root/private_data/cuda-12.8
```

Build:

```bash
.venv/bin/cmake --build build-vision -j 44
```

Notes from the configure step:

- llama.cpp version 0.4.1-dev, ggml commit `83f43b71`.
- 4 projector files are kept (glm5next;inkling2v;qwen2vl;qwen3vl), 42 of llama.cpp's are left out.
- ggml-cuda is built without the quantized-weight matmul instances.
- FlashAttention K-V combination: f16-f16.
- NCCL is not found; multi-GPU performance is suboptimal (single L20 here, so it does not matter).
- CUDA host compiler is GNU 13.3.0.
