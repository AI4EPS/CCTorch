from setuptools import setup

setup(
    name="CCTorch",
    version="0.1.4.dev1",
    long_description="Cross-Correlation using Pytorch",
    long_description_content_type="text/markdown",
    packages=["cctorch"],
    install_requires=["torch", "torchvision", "torchaudio", "h5py", "matplotlib", "numpy", "pandas", "pyarrow", "obspy", "fsspec", "scipy", "scikit-learn", "tqdm", "zarr"],
)
