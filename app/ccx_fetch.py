"""Find CalculiX (ccx), or fetch it once where the host does not have it.

ADDED 2026-12-31 for Streamlit Community Cloud. Asking for calculix-ccx in
packages.txt makes the whole app depend on which Debian the host runs (Debian
13 does not package it, and a missing package fails the install). These builds
from conda-forge need only glibc 2.17, so the host's version does not matter.

Exact files, checked against the SHA-256 written here BEFORE anything is
unpacked, and only the named files are taken from each. CalculiX is GPL-2.0-
or-later (source: http://www.calculix.de); it is downloaded and run as a separate
program, not shipped with this project. CADAI_CCX_DOWNLOAD=0 turns this off.
"""
from __future__ import annotations

import hashlib
import io
import os
import platform
import posixpath
import shutil
import tarfile
import tempfile
import threading
import urllib.request
import zipfile

BASE = "https://conda.anaconda.org/conda-forge/linux-64/"
VERSION = "2.23"
DOWNLOAD_MB = 10
# (package, sha256, the files wanted from it). Together these cover every
# library ccx loads apart from glibc itself.
PACKAGES = (
    ("calculix-2.23-pl5321h92dc11e_8.conda",
     "b0295e07a4a697ed510cd17e3f1451be00ffd7c28312aec201e7e4773abd7836",
     ("bin/ccx",)),
    ("arpack-3.9.1-nompi_hf03ea27_102.conda",
     "6d71343420292132be0192ddd962b308f7b8a0a0630d1db83fb9d65e8167c6ce",
     ("lib/libarpack.so.2",)),
    ("libblas-3.11.0-10_h978bd12_netlib.conda",
     "38668b1a0f2cea27ddd8cb1ee573ab1494afda6c52c3c9ffa23c96669de35c1f",
     ("lib/libblas.so.3",)),
    ("liblapack-3.11.0-10_he2a6e96_netlib.conda",
     "3f83565d7a1b60f45324e92f47f509a6e833e812ef842618ce38e74f642ff66c",
     ("lib/liblapack.so.3",)),
    ("libgfortran5-15.3.0-hee799c6_10.conda",
     "41ca03c9d242c8782ca67846397ccaa7d566da10ff9f4291a0d6832fe11e0cf8",
     ("lib/libgfortran.so.5",)),
    ("libgcc-15.3.0-h3363355_10.conda",
     "6014bfcf44c48c11cc7fd03252a31270e6566e0b2453fad719df42fdff20d41f",
     ("lib/libgcc_s.so.1", "lib/libquadmath.so.0")),
    ("libgomp-15.3.0-he0feb66_10.conda",
     "e60c5f4631cd547e3bb0d1a2a63e8f42d714666528fd6e10bdbff14e7c13e1c1",
     ("lib/libgomp.so.1.0.0",)),
)
SAVE_AS = {"lib/libgomp.so.1.0.0": "lib/libgomp.so.1"}
_LOCK = threading.Lock()


def _homes():
    """Where the unpacked copy may live, best first."""
    cache = os.environ.get("XDG_CACHE_HOME") or \
        os.path.join(os.path.expanduser("~"), ".cache")
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return [os.path.join(cache, "cadai", "ccx-" + VERSION),
            os.path.join(tempfile.gettempdir(), f"cadai-{uid}",
                         "ccx-" + VERSION)]


def _mine(path):
    """Never run a program another user of the machine could have put there."""
    try:
        st = os.stat(path)
        return st.st_uid == os.getuid() and not st.st_mode & 0o022
    except OSError:
        return False


def find():
    """Path of a usable ccx, or None."""
    path = shutil.which("ccx")
    if path:
        return path
    if not can_download():
        return None
    for home in _homes():
        ccx = os.path.join(home, "bin", "ccx")
        if _mine(home) and _mine(ccx):
            return ccx
    return None


def can_download():
    return (os.environ.get("CADAI_CCX_DOWNLOAD", "1") != "0"
            and platform.system() == "Linux"
            and platform.machine() == "x86_64"
            and platform.libc_ver()[0] == "glibc")


def ensure():
    """Path of ccx, downloading it if need be. Raises OSError with a reason."""
    with _LOCK:
        path = find()
        if path:
            return path
        if not can_download():
            raise OSError("CalculiX is not installed on this server.")
        try:
            files = [(SAVE_AS.get(want, want), data)
                     for name, sha, wants in PACKAGES
                     for want, data in _wanted(_download(name, sha), wants)]
        except Exception as ex:
            raise OSError(f"CalculiX could not be downloaded ({ex}).") from ex
        why = None
        for home in _homes():
            try:
                _install(files, home)
            except OSError as ex:
                why = ex
                continue
            path = find()
            if path:
                return path
        raise OSError(f"CalculiX could not be saved on this server ({why}).")


def _download(name, sha):
    with urllib.request.urlopen(BASE + name, timeout=30) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"{name} does not match its checksum")
    return data


def _wanted(package, wants):
    """[(name, bytes)] from a .conda package (a zip holding a .tar.zst)."""
    import zstandard
    with zipfile.ZipFile(io.BytesIO(package)) as z:
        inner = next(n for n in z.namelist() if n.startswith("pkg-"))
        raw = zstandard.ZstdDecompressor().stream_reader(z.open(inner)).read()
    out = []
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for want in wants:
            m = t.getmember(want)
            for _ in range(5):            # libfoo.so.3 -> libfoo.so.3.11.0
                if not m.issym():
                    break
                m = t.getmember(posixpath.normpath(posixpath.join(
                    posixpath.dirname(m.name), m.linkname)))
            out.append((want, t.extractfile(m).read()))
    return out


def _install(files, home):
    """Write everything beside the target, then move it into place whole, so
    a half-written copy is never found."""
    parent = os.path.dirname(home)
    os.makedirs(parent, mode=0o700, exist_ok=True)
    if not _mine(parent):
        raise OSError(f"{parent} belongs to someone else")
    tmp = tempfile.mkdtemp(prefix="ccx-", dir=parent)
    try:
        for rel, data in files:
            path = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)
            os.chmod(path, 0o755)
        try:
            os.rename(tmp, home)
        except OSError:
            if not os.path.exists(os.path.join(home, "bin", "ccx")):
                raise                     # not just another process's win
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
