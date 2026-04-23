from pathlib import Path
import os

from setuptools import find_namespace_packages, setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent


def _read_requirements() -> list[str]:
    requirements_path = ROOT / "requirements.txt"
    requirements = []
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        requirements.append(stripped)
    return requirements


def _nvcc_flags() -> list[str]:
    flags = [
        "-O3",
        "--expt-relaxed-constexpr",
        "-std=c++17",
        "-gencode=arch=compute_90,code=sm_90",
        "-gencode=arch=compute_90a,code=sm_90a",
    ]
    threads = os.getenv("NVTE_BUILD_THREADS_PER_JOB")
    if threads:
        flags.append(f"--threads={threads}")
    return flags


ext_modules = [
    CUDAExtension(
        name="infiniPipe._rope_ops",
        sources=[
            "infiniPipe/csrc/fused_rope.cpp",
            "infiniPipe/csrc/fused_rope_cuda.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3", "-fvisibility=hidden", "-std=c++17"],
            "nvcc": _nvcc_flags(),
        },
    ),
]


setup(
    name="infiniPipe",
    version="0.1.0",
    packages=find_namespace_packages(
        include=["infiniPipe", "infiniPipe.*"],
        exclude=["infiniPipe.csrc", "infiniPipe.model.meta_configs"],
    ),
    install_requires=_read_requirements(),
    include_package_data=True,
    package_data={"infiniPipe.model": ["meta_configs/*.json"]},
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
)
