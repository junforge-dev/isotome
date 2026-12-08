# Managed AI installation inputs

The requirements files contain the pinned transitive runtime dependencies and SHA-256 digests of their compatible PyPI distributions. They were resolved with uv 0.11.26 for CPython 3.12.13 (TotalSegmentator and MONAI) and 3.9.25 (PyRadiomics). macOS Torch wheels require Apple Silicon and macOS 14 or later. PyRadiomics also supports Intel macOS. The Windows target is x64. Each tool has an independent virtual environment. The installer verifies the uv wheel and model payloads separately, and uv verifies the managed interpreter and Python packages.

## Apple Silicon PyRadiomics wheel

The upstream 3.1.0 release supplies x64 Windows and Intel macOS CPython 3.9 wheels. This directory includes the corresponding native Apple Silicon build for installations without Xcode. The wheel contains the upstream BSD 3-Clause license. The algorithm and C extension sources are upstream 3.1.0.

Build on macOS arm64 with Xcode command-line tools and uv. Download the official [PyRadiomics 3.1.0 source distribution](https://pypi.org/project/pyradiomics/3.1.0/#files). Its SHA-256 digest is `24722c962a6bbd09bc39c1c67dbffe92435f9692a421fabaae8a6b4511eb48e4`. The sdist omits two headers. Restore them from the release commit recorded in its radiomics/_version.py and verify them before building.

```sh
tar -xf pyradiomics-3.1.0.tar.gz
cd pyradiomics-3.1.0
upstream=https://raw.githubusercontent.com/AIM-Harvard/pyradiomics/6a761c4eb01905cfcb1139b0b158547c55edd4df/radiomics/src
curl -fsSL "$upstream/cmatrices.h" -o radiomics/src/cmatrices.h
curl -fsSL "$upstream/cshape.h" -o radiomics/src/cshape.h
shasum -a 256 -c <<'HASHES'
f16392013723c6d1544246b0e9e79438ddaccb8f24fabe4f0ece80d291e09711  radiomics/src/cmatrices.h
56df4f74e3b88884aab17d4073ce7129a4c98c61eeb3ea62cbda419fb72ca800  radiomics/src/cshape.h
HASHES
# Align stale project metadata with the sdist PKG-INFO and release commit.
sed -i '' 's/^version = "3.0.1a1"/version = "3.1.0"/' pyproject.toml
uv venv --python 3.9.25 /tmp/vp-radio-build39
uv pip install -p /tmp/vp-radio-build39/bin/python numpy==1.26.4 setuptools==70.3.0 wheel==0.44.0
export MACOSX_DEPLOYMENT_TARGET=11.0 SOURCE_DATE_EPOCH=1684322045
export CFLAGS="-g0 -ffile-prefix-map=$PWD=."
/tmp/vp-radio-build39/bin/python setup.py bdist_wheel
shasum -a 256 dist/*.whl
```

The installer pins the shipped wheel digest in managed_ai.py. Rebuilding with another compiler or SDK can change its digest.
