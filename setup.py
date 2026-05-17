from setuptools import setup, find_packages

setup(
    name="quantopt",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=2.0",
        "yfinance>=0.2",
        "matplotlib>=3.7",
        "PyQt6>=6.5",
        "ib_insync>=0.9.86",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "jupyter>=1.0", "ipykernel>=6.0"],
    },
)
