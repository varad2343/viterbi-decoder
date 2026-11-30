"""K=7, rate-1/2 convolutional coding with Viterbi decoding."""
from .codec import (G0, G1, K, MEMORY, N_STATES, RATE, decode_hard,  # noqa: F401
                    decode_soft, encode)
