# viterbi-decoder

![viterbi-decoder technical overview](docs/figure.jpg)

Rate-1/2, constraint-length-7 convolutional code (generators 171/133 octal, the
code used in 802.11a/g and many satellite links) with:

* a Python reference model: encoder, hard-decision and soft-decision Viterbi
  decoders, BPSK/AWGN channel, Monte-Carlo BER simulation, and analytical
  references (uncoded BPSK, distance spectrum, union bounds);
* a synthesizable-style Verilog-2005 hard-decision Viterbi decoder (and encoder)
  that is co-simulated with Icarus Verilog and checked **bit-exactly** against
  the Python model on noisy frames.

![BER curves](docs/ber_curves.png)

## Features

**Python model (`viterbi/`)**

* `codec.py` – encoder with zero-tail termination; one vectorised ACS/traceback
  core (many frames in parallel) used by both decoders. Hard decision uses the
  Hamming metric with integer path metrics exactly as in the RTL; soft decision
  uses the correlation metric (ML for AWGN).
* `channel.py` – BPSK mapping, AWGN with Eb/N0 defined per information bit (one
  noise-scaling function for coded and uncoded links, so the code rate is
  always charged), hard slicer, binary symmetric channel.
* `theory.py` – Q-function, uncoded BPSK BER, the code's distance spectrum
  enumerated from its own trellis, soft- and hard-decision union bounds.
* `ber.py` – Monte-Carlo BER with a minimum-error / maximum-bit stopping rule.
* `hdl.py` – generates stimulus files, runs `iverilog`/`vvp`, parses results.

**RTL (`rtl/`)**

* `viterbi_decoder.v` – 64 parallel add-compare-select units (one trellis
  stage per accepted symbol pair), 16-bit path metrics, full-frame survivor
  memory (64 decision bits per stage, up to 1024 stages), traceback from
  state 0 at one stage per clock, then in-order streaming of the decoded bits.
  Valid/ready input handshake; frames are delimited by `in_last`.
* `conv_encoder.v` – registered streaming encoder.
* `tb/` – testbenches driven by hex stimulus files, with random input idle
  cycles and a watchdog. Pass/fail is decided in Python, never by the
  simulator exit code.

The Python model and the RTL share every convention that affects the output:
state numbering, predecessor ordering, ACS tie rule (take the `d = 1` branch
only when strictly better), initial metrics (0 for state 0, 1024 elsewhere)
and traceback from state 0.

## How to run

Requirements: Python 3 (tested with 3.12) with the packages in `requirements.txt`, and Icarus
Verilog (`iverilog`, `vvp`) on `PATH` or in the directory named by the
`IVERILOG_BIN` environment variable.

```bash
pip install -r requirements.txt
python -m pytest              # runs every test, Python and RTL; non-zero exit on any failure
python scripts/demo_ber.py    # BER simulation, writes docs/ber_curves.png and docs/ber_results.csv
```

The RTL tests fail (they do not skip) if Icarus Verilog cannot be found. On
Windows, for example: `set IVERILOG_BIN=D:\iverilog\bin` before running pytest.

## Tests

`python -m pytest` runs 21 tests (about 15 s here):

* encoder impulse response equals the generator polynomials; linearity; tail
  termination;
* noiseless round trip (hard and soft) for 1 to 1000-bit frames;
* every sampled weight-4 error pattern in a short frame is corrected (dfree = 10);
* hard and soft decoders are maximum-likelihood: compared with brute-force
  search over all 256 codewords of an 8-bit frame, 300 random received words each;
* free distance computed from the trellis is 10;
* uncoded BPSK simulation agrees with Q(sqrt(2 Eb/N0)) within 4 binomial sigma
  at 0, 4 and 7 dB (2e6 bits each);
* soft-decision BER at 3.5 dB lies between 0.4x and 1x the union bound;
  hard-decision BER at 5 dB is below its union bound;
* RTL encoder matches Python on 6 frames;
* RTL decoder matches the Python hard-decision decoder bit for bit (tail bits
  included) on 48 back-to-back frames: 8 lengths from 1 to 1018 data bits,
  each over a binary symmetric channel with crossover probability
  0, 0.02, 0.05, 0.08, 0.11 and 0.14. The test also asserts that at least 5 of
  those frames still contain decoding errors, so ties and wrong survivor
  choices are exercised. The same noisy frame decoded 4 times back-to-back
  must give identical outputs.

### Injected-bug check

Each bug below was patched in, the full suite was run, and the patch was
reverted. Every one made the suite fail with assertion failures:

| # | Injected bug | Tests that failed |
|---|---|---|
| 1 | G1 = 131 instead of 133 in the Python model | 6, incl. RTL encoder/decoder match, dfree = 10 |
| 2 | RTL ACS tie rule `<=` instead of `<` | 2 (RTL bit-exact, back-to-back) |
| 3 | RTL path metrics not re-initialised between frames | 1 (RTL bit-exact on 48 frames) |
| 4 | RTL traceback starts one stage early | 2 (RTL bit-exact, back-to-back) |
| 5 | Sign of the soft-decision metric flipped | 7, incl. ML brute-force check |
| 6 | Code rate left out of the coded-link noise scaling (3 dB error) | 2 (union-bound BER checks) |

## Measured results

From `python scripts/demo_ber.py` (seed 2024, 1000-bit frames; each point
stops at 500 bit errors or 2e7 bits). Full table: `docs/ber_results.csv`.

| Eb/N0 (dB) | Uncoded sim | Uncoded theory | Hard Viterbi sim | Soft Viterbi sim | Soft union bound |
|---|---|---|---|---|---|
| 3.0 | 2.30e-2 | 2.29e-2 | 2.53e-2 | 3.34e-4 | 7.81e-4 |
| 3.5 | – | – | 1.16e-2 | 7.54e-5 | 1.14e-4 |
| 4.0 | 1.32e-2 | 1.25e-2 | 4.21e-3 | 9.65e-6 (193 errors / 2e7 bits) | 1.88e-5 |
| 4.5 | – | – | 1.80e-3 | 1.95e-6 (39 errors / 2e7 bits) | 3.03e-6 |
| 5.0 | 5.85e-3 | 5.95e-3 | 5.78e-4 | – | – |
| 6.0 | 2.51e-3 | 2.39e-3 | 3.69e-5 | – | – |
| 6.5 | – | – | 6.70e-6 (134 errors / 2e7 bits) | – | – |

Other measured facts:

* Distance spectrum enumerated from the trellis: dfree = 10; number of error
  events A_d = 11, 38, 193, 1331 and total information weight B_d = 36, 211,
  1404, 11633 for d = 10, 12, 14, 16.
* Hard decision needs roughly 2 dB more Eb/N0 than soft decision for the same
  BER in the measured range (e.g. about 1e-5: soft 4.0 dB, hard between 6.0 and 6.5 dB).
* RTL co-simulation: 48 frames, 11 994 trellis stages, 1656 channel bit flips,
  14 frames with residual errors (996 residual bit errors), output identical
  to the Python model on every bit.

BER is counted over information bits only. The 6 tail bits are transmitted
but the Eb/N0 axis uses the nominal rate 1/2 (the 0.6 % tail overhead on
1000-bit frames, 0.026 dB, is not charged).

## Limitations

* Simulation only. The RTL has been simulated with Icarus Verilog; it has not
  been synthesised, timed or run on an FPGA, so no clock frequency, area or
  power figures are claimed.
* The decoder is hard-decision only in hardware; soft decision exists only in
  the Python model.
* Full-frame traceback: survivor memory grows with frame length (64 bits per
  stage, 1024 stages max) and the decoder does not accept a new frame while
  tracing back and streaming out (about 3 clocks per stage overall). A
  production decoder would use a sliding-window traceback with a fixed depth.
* Survivor memory is read asynchronously, which maps to distributed RAM rather
  than block RAM on most FPGAs.
* 16-bit path metrics without normalisation are sized for the 1024-stage
  maximum; longer frames would need modulo metric arithmetic or renormalisation.
* No output back-pressure; frames must be zero-terminated.
* BER points with fewer than about 100 errors (soft 4.5 dB, hard 6.5 dB) carry
  large statistical uncertainty.
