# Vision-LLM-20243795

## Jetson 설치 메모

### llama-cpp-python 설치 (Orin GPU용만 빌드)

```bash
cd ~/vision-llm
source .venv/bin/activate
export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CMAKE_BUILD_PARALLEL_LEVEL=4
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=87"
pip install -v --no-cache-dir llama-cpp-python==0.3.38
```

설치 확인 (`0.3.38 True`가 나오면 성공)

```bash
python -c "import llama_cpp; print(llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())"
```
