"""
All our CUDA extensions in one package, `opensf-cuda`:

    pip install --no-build-isolation --no-deps ./assets/cuda

The .cpp and .cu files of every folder in EXTENSIONS are compiled to the module opensf_cuda.<folder>.
The Python part is not installed, it stays in the repo: `from assets.cuda.chamfer3D import nnChamferDis`.
"""
from glob import glob
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

EXTENSIONS = ['chamfer3D', 'mmcv', 'histlib', 'im2ht']
FLAGS = ['-O3', '-DCCCL_IGNORE_DEPRECATED_CUDA_BELOW_12', '-DTHRUST_IGNORE_CUB_VERSION_CHECK']

setup(
    name='opensf-cuda',
    version='1.0.0',
    description='CUDA extensions of OpenSceneFlow',
    url='https://github.com/KTH-RPL/OpenSceneFlow',
    packages=[],
    ext_modules=[
        CUDAExtension(
            name=f'opensf_cuda.{folder}',
            sources=sorted(glob(f'{folder}/*.cpp') + glob(f'{folder}/*.cu')),
            extra_compile_args={'cxx': FLAGS, 'nvcc': FLAGS},
        ) for folder in EXTENSIONS
    ],
    cmdclass={'build_ext': BuildExtension},
)
