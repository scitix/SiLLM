from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import pybind11
import glob
import os

LIBNAME="albireo"
RELEASE=True
# src_list = [
#     "binding.cc", 
#     "block_manager.cc", 
#     "sequence.cc", 
#     "scheduler.cc", 
#     "tracker.cc", 
#     "output_processor.cc", 
#     "util.cc"
# ]

src_list = glob.glob("*.cc")

include_dirs = [pybind11.get_include()]
extra_link_args = [
            '-lpthread', 
            '-lrt', 
            '-lboost_system', 
            '-lboost_filesystem', 
            '-lboost_program_options', 
            '-lboost_regex', 
            '-lboost_thread',
        ]

if "CONDA_PREFIX" in os.environ: # To support conda environment
    include_dirs.append(f'{os.environ["CONDA_PREFIX"]}/include')
    extra_link_args.append(f'-L{os.environ["CONDA_PREFIX"]}/lib')
    

albireo = [
    Extension(
        LIBNAME, 
        src_list, 
        include_dirs=include_dirs, 
        language="c++", 
        extra_link_args=extra_link_args, 
        extra_compile_args=['-std=c++17', '-O3' if RELEASE else '-g', '-Wno-attributes']
    ),
]

class ParallelBuildExt(build_ext):
    def build_extensions(self):
        import multiprocessing
        import os
        num_jobs = min(os.cpu_count()//2, 16)
        self.parallel = num_jobs
        super().build_extensions()

setup(
    name=LIBNAME,
    ext_modules=albireo,
    cmdclass={'build_ext': ParallelBuildExt},
)
