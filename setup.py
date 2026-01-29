from setuptools import setup, find_packages

setup(
    name="rl-forecasting-pipeline",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "accelerate>=0.20.0",
        "trl>=0.7.0",
        "peft>=0.7.0",
        "requests>=2.31.0",
        "aiohttp>=3.9.0",
        "python-dateutil>=2.8.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "python-dotenv>=1.0.0",
    ],
    entry_points={
        "console_scripts": [
            "rl-forecasting=rl_forecasting.main:main",
        ],
    },
)
