from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="federated-learning-privacy-analytics",
    version="1.0.0",
    author="Tanishk Dagar",
    author_email="tanishkdagar2024@gmail.com",
    description="Federated Learning for Privacy-Preserving Data Analytics: Updated Implementation Framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/federated-learning-privacy-analytics",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security :: Cryptography",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.4.0",
        ],
        "gpu": [
            "tensorflow-gpu>=2.15.0",
        ],
        "privacy": [
            "pytorch-dp>=0.1.0",
            "opacus>=1.4.0",
        ],
        "all": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.4.0",
            "tensorflow-gpu>=2.15.0",
            "pytorch-dp>=0.1.0",
            "opacus>=1.4.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "fl-train=src.cli:train",
            "fl-evaluate=src.cli:evaluate",
            "fl-dashboard=src.cli:dashboard",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config/*.yaml", "config/*.json", "data/*.csv"],
    },
    keywords=[
        "federated learning",
        "privacy preservation",
        "differential privacy",
        "secure aggregation",
        "machine learning",
        "distributed systems",
        "healthcare AI",
        "financial AI",
        "IoT",
    ],
)
