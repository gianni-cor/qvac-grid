"""Extract only build inputs from hash-pinned CUDA source archives."""
import hashlib
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile


# DeepGEMM 0.2.8 is distributed separately. Only its headers are needed.
ARCHIVES = (
    ("deep_gemm/include/",
     "73/ee/5256e2f3799a3fa44c2dff04ea5c12ecd9fbb8a2df11b7e279c3c85b2a6e/"
     "sgl_deep_gemm-0.2.8-py3-none-manylinux2014_x86_64.whl",
     "ae66992a5a165129d687ad6ab861ac04d71af3260a51fb9c19fb2669bb5e4032"),
    ("humming/include/",
     "c4/5d/692bb0ac2d62dc5bbaf291f9ac5da125334ba6a6647709b6021822a6a48e/"
     "humming_kernels-0.1.18-cp310-abi3-manylinux_2_28_x86_64.whl",
     "3eee5f7365457708a8962c852a4c797d99439a450dfe16fee47cc39664d080d4"),
    ("flashinfer/data/",
     "7e/22/c96155b9959c0fb37ce179c7b1053552c170ab875bbbfc75406c9024c36f/"
     "flashinfer_python-0.7.4-py3-none-any.whl",
     "a051a62e09a2738e8b0de47a1944fd2f0f3eff01b728b662141ea660cb09dd32"),
)


def extract(root):
    with tempfile.TemporaryDirectory() as tmp:
        for prefix, path, digest in ARCHIVES:
            archive = Path(tmp) / Path(path).name
            urllib.request.urlretrieve("https://files.pythonhosted.org/packages/" + path, archive)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"{archive.name} has an unexpected digest")
            with zipfile.ZipFile(archive) as wheel:
                # CCCL and libcudacxx also ship extensionless standard headers.
                files = [name for name in wheel.namelist()
                         if name.startswith(prefix) and not name.endswith((".py", ".so", ".a"))]
                if not files:
                    raise ValueError(f"{archive.name} has no sources under {prefix}")
                wheel.extractall(root, members=files)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
