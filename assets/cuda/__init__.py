try:
    import opensf_cuda
except ImportError as e:
    raise ImportError("Our CUDA extensions are not installed, compile them with: pip install --no-build-isolation --no-deps ./assets/cuda") from e
