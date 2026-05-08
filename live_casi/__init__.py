"""live-casi: Causal Amplification Security Index analysis toolkit."""

__version__ = '1.0.0'


def nano_casi_artifact_path():
    """Return the installed Nano-CASI IEEE NANO 2026 artifact directory."""
    from pathlib import Path
    return Path(__file__).resolve().parent / 'artifacts' / 'nano_casi_ieee_nano_2026'

from .core import (
    LiveCASI,
    LiveCASIWithStorage,
    compute_signal,
    compute_crypto_signal,
    compute_deep_signal,
    compute_casi_score,
    compute_amplified_score,
    compute_signal_with_ci,
    STRATEGY_NAMES,
    CRYPTO_STRATEGY_NAMES,
    DEEP_STRATEGY_NAMES,
    IMPL_STRATEGY_NAMES,
    DEEP_BASELINE_FLOOR,
    Z_THRESHOLD,
    casi_verdict,
    main,
)
from .ciphers import CIPHERS
from .identify import identify_cipher, get_profiles as get_cipher_profiles
from .scanner import scan_binary, detect_regions
from .benchmark import run_frontier_benchmark, ACADEMIC_FRONTIERS
from .probe import generate_probe, verify_probe, compare_probes
from .frontier import find_frontier, sweep_all_frontiers, format_frontier_table
from .nist_compare import compare_cipher, compare_all, format_comparison_table

# Network tools — optional (require scapy)
try:
    from .network import analyze_pcap, live_monitor
except ImportError:
    pass  # scapy not installed, network features unavailable

# Causal knowledge graph — optional (requires dotcausal)
try:
    from .causal import generate_causal_graph
except ImportError:
    pass  # dotcausal not installed, causal features unavailable

# PQC analysis — optional (requires pqcrypto)
try:
    from .pqc import pqc_analyze, pqc_compare, pqc_causal, PQC_FAMILIES, PQC_CONFIGS
except ImportError:
    pass  # pqcrypto not installed, PQC features unavailable

# Academia AI detection
from .academia import analyze_text, analyze_pdf, AcademiaResult

# Author fingerprinting
from .fingerprint import (
    byte_vector, full_vector, rank_fusion_match,
    Fingerprinter,
)

# Text AI detection (token-residuum method)
from .text_detect import (
    residuum_histogram, compute_reference, detect_ai,
    detect_segments, dose_response_validate,
)

# AI tool signature detection
from .tool_signatures import (
    detect_tools, multi_signal_score,
    chatgpt_markers, deepl_markers, paraphrase_markers,
)

# Model collapse detection & prevention
from .collapse import (
    detect_collapse, measure_collapse_risk,
    compute_generation_casi, CollapseMonitor,
    zipf_repair_score, diversity_score,
)

# Neural network weight/activation analysis
from .nn_analysis import (
    global_quantile_matrix, weight_to_casi_input,
    layer_casi, model_casi_profile,
    activation_casi, gradient_casi,
)
