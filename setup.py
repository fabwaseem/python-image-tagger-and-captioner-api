"""Setup script for image_classifier package."""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

# This repository uses a flat layout where the package root is the current
# directory. Expose it as the import package `image_classifier` and map child
# packages under it.
subpackages = find_packages(where=".")
packages = ["image_classifier"] + [f"image_classifier.{pkg}" for pkg in subpackages]

setup(
    name="image-classifier",
    version="1.0.0",
    author="Your Name",
    description="AI-powered image classification and tagging system",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=packages,
    package_dir={"image_classifier": "."},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "image-classifier=image_classifier.cli:main",
        ],
    },
)
