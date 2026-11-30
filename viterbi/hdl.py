"""Run the Verilog RTL under Icarus Verilog and collect its output.

The simulator is located through the IVERILOG_BIN environment variable
(directory containing iverilog/vvp) or else through PATH. A missing simulator
raises an error: RTL tests fail rather than silently skip.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RTL = ROOT / "rtl"
TB = ROOT / "tb"
TIMEOUT_S = 300


def _tool(name: str) -> str:
    bindir = os.environ.get("IVERILOG_BIN")
    if bindir:
        for cand in (Path(bindir) / name, Path(bindir) / f"{name}.exe"):
            if cand.exists():
                return str(cand)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"'{name}' not found. Install Icarus Verilog or set IVERILOG_BIN "
            "to the directory that contains iverilog and vvp.")
    return found


def _run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p.stdout


def _bits(line: str) -> np.ndarray:
    """Parse a line of simulator output; unknown values (x/z) become -1."""
    return np.array([int(ch) if ch in "01" else -1 for ch in line], dtype=np.int8)


def compile_and_run(top: str, sources, workdir: Path, plusargs: dict) -> str:
    workdir = Path(workdir).resolve()
    vvp_file = workdir / f"{top}.vvp"
    _run([_tool("iverilog"), "-g2005", "-Wall", "-s", top, "-o", str(vvp_file),
          *[str(s) for s in sources]], workdir)
    args = [f"+{k}={v}" for k, v in plusargs.items()]
    out = _run([_tool("vvp"), "-n", vvp_file.name, *args], workdir)
    if "DONE" not in out:
        raise RuntimeError(f"simulation did not complete:\n{out}")
    return out


def run_decoder(frames_rx, workdir: Path, seed: int = 1):
    """Decode a list of hard-decision code-bit frames (tail included) on the RTL.

    Returns a list of decoded-bit arrays, one per frame, tail bits included.
    """
    words = []
    for code in frames_rx:
        pairs = np.asarray(code, dtype=np.int64).reshape(-1, 2)
        for i, (c0, c1) in enumerate(pairs):
            last = int(i == len(pairs) - 1)
            words.append(c0 | (c1 << 1) | (last << 2))
    stim = Path(workdir) / "dec_in.hex"
    stim.write_text("\n".join(f"{w:x}" for w in words) + "\n")
    out = Path(workdir) / "dec_out.txt"
    log = compile_and_run("tb_viterbi", [RTL / "viterbi_decoder.v", TB / "tb_viterbi.v"],
                          workdir, {"IN": stim.name, "OUT": out.name, "NSYM": len(words),
                                    "NFRAMES": len(frames_rx), "SEED": seed})
    lines = out.read_text().split()
    return [_bits(ln) for ln in lines], log


def run_encoder(frames_bits, workdir: Path, seed: int = 1):
    """Encode frames (data bits; the 6-bit zero tail is appended here) on the RTL."""
    words = []
    for bits in frames_bits:
        full = list(np.asarray(bits, dtype=np.int64)) + [0] * 6
        for i, b in enumerate(full):
            words.append(int(b) | (int(i == len(full) - 1) << 1))
    stim = Path(workdir) / "enc_in.hex"
    stim.write_text("\n".join(f"{w:x}" for w in words) + "\n")
    out = Path(workdir) / "enc_out.txt"
    log = compile_and_run("tb_encoder", [RTL / "conv_encoder.v", TB / "tb_encoder.v"],
                          workdir, {"IN": stim.name, "OUT": out.name, "NSYM": len(words),
                                    "SEED": seed})
    lines = out.read_text().split()
    return [_bits(ln) for ln in lines], log
