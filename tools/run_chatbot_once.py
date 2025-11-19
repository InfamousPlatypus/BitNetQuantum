"""Text generation demo using BitNet + Quantum backend.

This script demonstrates the full pipeline:
1. Text input -> Tokenization
2. Classical BitNet forward pass -> A8 feature vector
3. **QUANTUM BACKEND**: A8 -> Qutrit encoding -> PQC execution on simulator
4. Quantum measurement -> Decoded output
5. Output -> Detokenization -> Text response

The quantum backend is used in step 3 to accelerate the final layer.
"""
import numpy as np
import os
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Add logging to show quantum backend usage
import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def get_simple_tokenizer():
    """Simple tokenizer for demo purposes."""
    # In production, you'd use transformers tokenizer
    vocab = {
        '<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3,
        'hello': 4, 'world': 5, 'quantum': 6, 'computer': 7,
        'the': 8, 'is': 9, 'a': 10, 'using': 11,
        'backend': 12, 'simulator': 13, 'yes': 14, 'no': 15,
        'output': 16, 'result': 17, 'answer': 18, 'question': 19
    }
    id_to_token = {v: k for k, v in vocab.items()}
    
    def encode(text):
        tokens = text.lower().split()
        return [vocab.get(t, vocab['<unk>']) for t in tokens]
    
    def decode(ids):
        return ' '.join([id_to_token.get(i, '<unk>') for i in ids])
    
    return encode, decode, vocab


def try_load_bitnet_tokenizer():
    """Attempt to load the repository BitNet tokenizer if available."""
    try:
        from BitNet.gpu.tokenizer import Tokenizer as BitNetTokenizer  # type: ignore
        tk_path = os.environ.get("BITNET_TOKENIZER_PATH")
        if not tk_path:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            candidate = os.path.join(repo_root, "BitNet", "gpu", "tokenizer.model")
            if os.path.isfile(candidate):
                tk_path = candidate
        if tk_path and os.path.isfile(tk_path):
            return BitNetTokenizer(tk_path)
    except Exception:
        return None
    return None


def try_load_gguf_tokens(gguf_path: Optional[str] = None):
    """Attempt to read GGUF metadata using the local my_gguf_reader to extract tokenizer tokens.

    Returns list[str] or None.
    """
    try:
        if gguf_path is None:
            gguf_path = os.environ.get("BITNET_PATH", "ggml-model-i2_s.gguf")
        gguf_path = str(Path(gguf_path))
        if not os.path.exists(gguf_path):
            return None
        # Import the lightweight reader included in tools
        from tools.my_gguf_reader import MyGGUFReader
        reader = MyGGUFReader(gguf_path)
        tokens = reader.kv.get("tokenizer.ggml.tokens") or reader.kv.get("tokenizer.ggml.vocab")
        if tokens and isinstance(tokens, list):
            return tokens
    except Exception:
        pass
    return None


def a8_to_token_ids_from_a8(a8_row, num_tokens=4):
    """Convert an A8 ternary row into a small list of integer ids via base-3 chunking."""
    arr = np.asarray(a8_row, dtype=int).ravel()
    L = arr.size
    num_tokens = max(1, min(8, int(num_tokens)))
    chunk_size = (L + num_tokens - 1) // num_tokens
    tids = []
    for i in range(num_tokens):
        start = i * chunk_size
        end = min(L, start + chunk_size)
        chunk = arr[start:end]
        if chunk.size == 0:
            digits = np.zeros(chunk_size, dtype=int)
        else:
            digits = (chunk + 1).astype(int)
            if digits.size < chunk_size:
                digits = np.concatenate([digits, np.zeros(chunk_size - digits.size, dtype=int)])
        tid = 0
        for d in digits:
            tid = tid * 3 + int(d)
        tids.append(int(tid))
    return tids


def a8_to_readable_string(a8_row: Sequence[int]) -> str:
    """Map an A8 ternary row into a short readable string deterministically.

    Strategy:
    - Convert each ternary value {-1,0,1} to digit {0,1,2} by adding 1.
    - Group digits in triplets; each triplet forms a base-3 number in 0..26.
    - Map 0..25 -> 'a'..'z', 26 -> space.
    - Join characters to form a small word.

    This is a simple deterministic, human-readable projection useful for
    debugging and as a fallback when tokenizer-based mapping doesn't give
    sensible English words.
    """
    arr = np.asarray(a8_row, dtype=int).ravel()
    digits = (arr + 1).astype(int)  # map -1->0,0->1,1->2
    # pad to multiple of 3
    if digits.size % 3 != 0:
        pad = 3 - (digits.size % 3)
        digits = np.concatenate([digits, np.ones(pad, dtype=int)])
    chars = []
    for i in range(0, digits.size, 3):
        trip = digits[i:i+3]
        idx = int(trip[0] * 9 + trip[1] * 3 + trip[2])
        if idx < 26:
            chars.append(chr(ord('a') + idx))
        else:
            chars.append(' ')
    # collapse multiple spaces and strip
    s = ''.join(chars)
    s = re.sub(r"\s+", ' ', s).strip()
    return s or '<unk>'


def run_text_generation(prompt: str = "hello quantum", encoding: str = 'basis', num_tokens: int = 4):
    """Run text generation with quantum backend.
    
    Args:
        prompt: Input text prompt
        
    Returns:
        Generated text response
    """
    logger.info("="*60)
    logger.info("BITNET QUANTUM TEXT GENERATION DEMO")
    logger.info("="*60)
    
    # Step 1: Tokenization
    logger.info("\n[STEP 1: TOKENIZATION]")
    logger.info(f"Input prompt: '{prompt}'")
    
    encode, decode, vocab = get_simple_tokenizer()
    input_ids = encode(prompt)
    logger.info(f"Tokenized input: {input_ids}")
    
    # Step 2: Classical BitNet forward pass
    logger.info("\n[STEP 2: CLASSICAL BITNET FORWARD PASS]")
    logger.info("Running classical BitNet model as feature extractor...")
    
    from classical_backbone.bitnet_loader import load_bitnet_weights
    try:
        bitnet = load_bitnet_weights()
        logger.info("BitNet weights loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load full BitNet weights: {e}")
        logger.info("Using stub implementation for demo")
        bitnet = None
    
    # Create input tensor (batch_size=1, seq_len=len(input_ids))
    # For demo, we'll use a simple embedding
    input_tensor = np.array([input_ids], dtype=np.float32)
    
    # Get A8 activation vector
    if bitnet and hasattr(bitnet, 'get_A8'):
        a8_vector = bitnet.get_A8(input_tensor)
    else:
        # Fallback: create deterministic A8 vector from input
        a8_vector = np.array([[
            1 if x % 3 == 0 else (-1 if x % 3 == 1 else 0) 
            for x in input_ids[:8]
        ]])
        # Pad or truncate to 8 elements
        if a8_vector.shape[1] < 8:
            a8_vector = np.pad(a8_vector, ((0,0), (0, 8-a8_vector.shape[1])))
        else:
            a8_vector = a8_vector[:, :8]
    
    logger.info(f"A8 feature vector extracted: shape={a8_vector.shape}")
    logger.info(f"A8 values: {a8_vector[0]}")
    logger.info("This is the output from the classical BitNet model.")
    
    # Step 3: QUANTUM BACKEND - This is where quantum processing happens!
    logger.info("\n" + "="*60)
    logger.info("[STEP 3: *** QUANTUM BACKEND PROCESSING ***]")
    logger.info("="*60)
    logger.info("The A8 vector is now processed by the quantum accelerator.")
    logger.info("This replaces the final linear layer with a quantum circuit.")
    
    from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits, decode_qutrit_measurement
    from quantum_accelerator.qutrit_circuit import create_pqc_ansatz, get_param_count
    from qutrit_utils.amplitude_encoder import amplitude_encode_a8
    from hybrid_framework.hybrid_model import LocalSimulatorBackend
    
    # Support two encoding modes: 'basis' (default) uses the existing 2-qubit-per-qutrit mapping.
    # 'amplitude' will amplitude-encode the A8 vector into minimal qubits and apply a small ansatz.
    encoding = (encoding or 'basis').lower()
    if encoding == 'amplitude':
        logger.info("\n3a. Amplitude-encoding A8 into minimal qubits...")
        prep_or_placeholder, num_qubits = amplitude_encode_a8(a8_vector[0])
        logger.info(f"    Created amplitude-prep circuit/placeholder with {num_qubits} qubits")

        # Build a small local-rotation ansatz on top of the amplitude state
        num_layers = 1
        # two params per qubit per layer (ry, rz)
        param_count = 2 * num_qubits * num_layers
        params = np.random.randn(param_count) * 0.1

        # If using Qiskit circuits, attach rotations directly
        if hasattr(prep_or_placeholder, 'ry') or hasattr(prep_or_placeholder, 'initialize'):
            qc = prep_or_placeholder.copy()
            pidx = 0
            for layer in range(num_layers):
                for q in range(num_qubits):
                    theta = float(params[pidx]); pidx += 1
                    phi = float(params[pidx]); pidx += 1
                    qc.ry(theta, q)
                    qc.rz(phi, q)
        else:
            # placeholder path
            qc = {'prep': prep_or_placeholder, 'num_qubits': num_qubits, 'params': list(params)}
        logger.info(f"    Amplitude-mode PQC prepared (qubits={num_qubits}, params={param_count})")
    else:
        logger.info("\n3a. Encoding A8 to qutrit basis states...")
        logger.info(f"    Mapping ternary values {{-1,0,1}} to 2-qubit states {{|00>,|01>,|10>}}")

        prep_circuits = encode_data_to_qutrits(a8_vector, return_circuits=True)
        prep = prep_circuits[0] # Get the first circuit from the list
        logger.info(f"    Created preparation circuit with {prep.num_qubits} qubits")

        logger.info("\n3b. Building Parameterized Quantum Circuit (PQC)...")
        num_qutrits = a8_vector.shape[1]
        num_layers = 1
        param_count = get_param_count(num_qutrits, num_layers)
        params = np.random.randn(param_count) * 0.1  # Small random parameters
        logger.info(f"    PQC layers: {num_layers}")
        logger.info(f"    PQC parameters: {param_count}")

        qc = create_pqc_ansatz(prep, num_qutrits, num_layers, params)
        try:
            logger.info(f"    Full quantum circuit depth: {qc.depth()}")
        except Exception:
            pass
    # Save and print the circuit diagram for inspection (textual)
    try:
        if hasattr(qc, 'draw'):
            circ_text = qc.draw(output='text')
            logger.info("\n[DEBUG] Quantum circuit (textual, pre-measure):\n" + circ_text)
            try:
                # Resolve repository root reliably and write to an absolute path
                repo_root = Path(__file__).resolve().parents[1]
                out_path = repo_root / 'last_circuit.txt'
                cwd_out = Path.cwd() / 'last_circuit.txt'
                out_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info(f"[DEBUG] Attempting to write circuit to: {out_path} and {cwd_out}")
                # Try writing to both the repository root and current working directory
                def _safe_write(p: Path):
                    try:
                        with open(p, 'w', encoding='utf-8') as fh:
                            fh.write(circ_text)
                            fh.flush()
                            try:
                                os.fsync(fh.fileno())
                            except Exception:
                                pass
                        logger.info(f"[DEBUG] Circuit written to: {p}")
                        return True
                    except Exception as e:
                        logger.exception("Failed to write circuit to %s: %s", p, e)
                        return False

                _safe_write(out_path)
                if cwd_out.resolve() != out_path.resolve():
                    _safe_write(cwd_out)
            except Exception as e:
                logger.exception("Failed to write circuit to file: %s", e)
    except Exception:
        pass
    
    # Add measurements
    try:
        qc.measure_all()
    except:
        pass

    # Also export OpenQASM if the circuit is a Qiskit QuantumCircuit.
    qasm_text = None
    qasm_extract_exc = None
    if hasattr(qc, 'qasm'):
        try:
            # Try to transpile to basis gates first for gate-level QASM
            from qiskit import transpile
            try:
                t_qc = transpile(qc, basis_gates=['u3', 'cx'], optimization_level=2)
                if isinstance(t_qc, list) and t_qc:
                    t_qc = t_qc[0]
                qasm_text = str(t_qc.qasm()) if hasattr(t_qc, 'qasm') else None
            except Exception:
                # fallback to qc.qasm()
                try:
                    qasm_text = str(qc.qasm())
                except Exception as e:
                    qasm_extract_exc = f"qc.qasm() failed: {e!r}"
                    try:
                        qasm_text = str(qc.qasm(formatted=False))
                    except Exception as e2:
                        qasm_extract_exc = qasm_extract_exc + f"; qc.qasm(formatted=False) failed: {e2!r}"
                        qasm_text = None
        except Exception:
            # qiskit not available or transpile failed; try the circuit's qasm directly
            try:
                qasm_text = str(qc.qasm())
            except Exception as e:
                qasm_extract_exc = f"qiskit transpile/import failed or qc.qasm() failed: {e!r}"
                try:
                    qasm_text = str(qc.qasm(formatted=False))
                except Exception as e2:
                    qasm_extract_exc = qasm_extract_exc + f"; qc.qasm(formatted=False) failed: {e2!r}"
                    qasm_text = None

    # Always produce a last_circuit.qasm file. Prefer real OpenQASM when we can
    # extract it; otherwise write a clear fallback that contains the textual
    # circuit diagram and any exception text so the user can inspect what
    # happened. This avoids silent mismatches between the .txt and .qasm files.
    repo_root = Path(__file__).resolve().parents[1]
    out_qasm = repo_root / 'last_circuit.qasm'
    cwd_qasm = Path.cwd() / 'last_circuit.qasm'

    def _write_text(p: Path, text: str):
        try:
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(text)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except Exception:
                    pass
            logger.info(f"[DEBUG] Wrote file: {p}")
        except Exception:
            logger.exception("Failed to write file: %s", p)

    qasm_written = False
    if qasm_text:
        try:
            _write_text(out_qasm, qasm_text)
            if cwd_qasm.resolve() != out_qasm.resolve():
                _write_text(cwd_qasm, qasm_text)
            qasm_written = True
        except Exception:
            qasm_written = False

    if not qasm_written:
        # Compose a helpful fallback QASM file containing the textual circuit
        # and the repr of the circuit object. If we captured any transpile or
        # qasm extraction exceptions above they will already be in the logs;
        # include a short header explaining why QASM is missing.
        header = []
        header.append('// Fallback QASM: could not extract OpenQASM for this circuit.')
        header.append('// This file contains a textual circuit diagram and the Python repr')
        header.append('// of the circuit object for debugging. It is NOT valid OpenQASM.')
        header.append('')
        try:
            circ_text_obj = qc.draw(output='text') if hasattr(qc, 'draw') else str(qc)
            # qiskit may return a TextDrawing object; coerce to str
            try:
                circ_text = str(circ_text_obj)
            except Exception:
                circ_text = repr(circ_text_obj)
        except Exception:
            try:
                circ_text = str(qc)
            except Exception:
                circ_text = '<could not render circuit>'

        # Include any exception text observed during qasm extraction to aid debugging
        exc_block = ''
        if qasm_extract_exc:
            exc_block = '\n// QASM extraction exceptions:\n' + qasm_extract_exc + '\n'
        body = '\n'.join(header) + '\n' + circ_text + '\n' + exc_block + '\n\n' + 'repr: ' + repr(qc) + '\n'
        _write_text(out_qasm, body)
        if cwd_qasm.resolve() != out_qasm.resolve():
            _write_text(cwd_qasm, body)
    
    logger.info("\n3c. Executing on quantum simulator backend...")
    logger.info("    Backend: Qiskit Aer Simulator (local)")
    logger.info("    This simulates quantum hardware behavior")
    
    # Require a working Qiskit Aer backend. Fail fast if unavailable.
    backend = LocalSimulatorBackend()
    logger.info("    Running circuit with 1024 shots...")
    try:
        counts_list = backend.run_circuit([qc], shots=1024)
    except Exception as e:
        logger.exception("Quantum simulation failed: %s", e)
        raise
    counts = counts_list[0] if isinstance(counts_list, list) and counts_list else {}
    logger.info(f"    ✓ Quantum simulation complete!")
    logger.info(f"    Measurement outcomes: {len(counts)} different states observed")

    # Show top 3 outcomes
    top_outcomes = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3]
    logger.info("    Top measurement results:")
    for state, count in top_outcomes:
        logger.info(f"      |{state}> : {count} times ({100*count/1024:.1f}%)")

    # Also log the actual Qiskit circuit for inspection when possible
    try:
        if hasattr(qc, 'draw'):
            circ_text = qc.draw(output='text')
            logger.info("\n[DEBUG] Quantum circuit (textual):\n" + circ_text)
            # Attempt to write the textual circuit here as well (after transpile/run)
            try:
                repo_root = Path(__file__).resolve().parents[1]
                out_path = repo_root / 'last_circuit.txt'
                cwd_out = Path.cwd() / 'last_circuit.txt'
                logger.info(f"[DEBUG] Post-run attempt to write circuit to: {out_path} and {cwd_out}")
                def _safe_write_post(p: Path):
                    try:
                        with open(p, 'w', encoding='utf-8') as fh:
                            fh.write(circ_text)
                            fh.flush()
                            try:
                                os.fsync(fh.fileno())
                            except Exception:
                                pass
                        logger.info(f"[DEBUG] Post-run circuit written to: {p}")
                    except Exception as e:
                        logger.exception("Failed to write post-run circuit to %s: %s", p, e)

                _safe_write_post(out_path)
                if cwd_out.resolve() != out_path.resolve():
                    _safe_write_post(cwd_out)
            except Exception:
                pass
    except Exception:
        pass
    
    logger.info("\n3d. Decoding quantum measurement to ternary output...")
    decoded_ternaries = None
    if counts:
        # Get most frequent measurement
        top_state = max(counts.items(), key=lambda kv: kv[1])[0]
        bs = top_state.replace(' ', '')
        nbits = len(bs)
        # Qubit ordering in Qiskit bitstrings: leftmost char is qubit index (n-1), rightmost is qubit 0.
        # We encoded each qutrit as two qubits: q0 = 2*i, q1 = 2*i+1 (q0 is the lower index in the pair).
        # To reconstruct (b0,b1) for qutrit i, read characters at positions (n-1 - q0) and (n-1 - q1).
        num_qutrits_meas = nbits // 2
        ternaries = []
        rev = {"00": -1, "01": 0, "10": 1}
        for i_q in range(num_qutrits_meas):
            q0 = 2 * i_q
            q1 = 2 * i_q + 1
            pos0 = nbits - 1 - q0
            pos1 = nbits - 1 - q1
            b0 = bs[pos0]
            b1 = bs[pos1]
            pair = b0 + b1  # order (b0,b1) matching the encoder's (q0,q1)
            tern = rev.get(pair, 0)
            ternaries.append(int(tern))

        decoded_ternaries = np.array(ternaries, dtype=int)
        quantum_output = int(decoded_ternaries[0]) if decoded_ternaries.size > 0 else 0
        logger.info(f"    Most frequent state: |{top_state}>")
        logger.info(f"    Raw measured bits (leftmost=q{nbits-1} ... rightmost=q0): {bs}")
        logger.info(f"    Reconstructed per-qutrit bit-pairs (q0,q1 order) -> ternaries: {decoded_ternaries.tolist()}")
        logger.info(f"    Decoded first qutrit value (quantum_output): {quantum_output}")
    else:
        quantum_output = 0
        logger.info("    Using fallback value: 0")
    
    logger.info("\n" + "="*60)
    logger.info("QUANTUM BACKEND PROCESSING COMPLETE")
    logger.info("="*60)
    
    # Step 4: Convert quantum output to token(s)
    logger.info("\n[STEP 4: OUTPUT DECODING]")
    logger.info(f"Quantum output value: {quantum_output}")

    # Create token ids from decoded A8 (use quantum measurement if available)
    bitnet_tok = try_load_bitnet_tokenizer()
    gguf_tokens = try_load_gguf_tokens()
    # num_tokens controls how many output tokens we map from the decoded A8
    num_tokens = max(1, int(num_tokens))
    if decoded_ternaries is not None:
        logger.info(f"Using quantum-decoded A8 for token mapping: {decoded_ternaries}")
        used_a8 = decoded_ternaries
    else:
        used_a8 = a8_vector[0]
    token_ids = a8_to_token_ids_from_a8(used_a8, num_tokens=num_tokens)
    logger.info(f"Raw token ids from A8 (pre-mapping): {token_ids}")

    # If we have a GGUF tokenizer token list, prefer that (user requested GGUF usage)
    if gguf_tokens is not None:
        try:
            vocab_size = len(gguf_tokens)
            # Build a shortlist of word-like tokens (start with Ġ and alpha-only)
            # Prefer longer tokens (>=3 letters) to get real words instead of single characters
            common_word_ids = [i for i, t in enumerate(gguf_tokens) if re.match(r"^Ġ[A-Za-z]{3,}$", t)]
            if not common_word_ids:
                # Relax criteria: start with Ġ and at least 2 letters
                common_word_ids = [i for i, t in enumerate(gguf_tokens) if re.match(r"^Ġ[A-Za-z]{2,}$", t)]
            if not common_word_ids:
                # Relax further: contain letters/digits anywhere
                common_word_ids = [i for i, t in enumerate(gguf_tokens) if re.search(r"[A-Za-z0-9]", t)]
            if common_word_ids:
                mapped = [common_word_ids[int(tid) % len(common_word_ids)] for tid in token_ids]
                logger.info(f"Mapped token ids into GGUF common-word ids: {mapped[:10]} (sample)")
            else:
                mapped = [int(tid) % vocab_size for tid in token_ids]
                logger.info(f"Mapped token ids into GGUF vocab ids: {mapped}")

            # Convert token strings into text. Tokens use 'Ġ' as a space marker (GPT2-style)
            parts = [gguf_tokens[i] for i in mapped]
            decoded_parts = [p.replace('Ġ', ' ').strip() for p in parts]
            # Join into multi-token output (preserve order)
            decoded = ' '.join(decoded_parts)
            decoded = re.sub(r"\s+", " ", decoded).strip()
            # fallback to a readable projection if decoded looks empty
            if not re.search(r"[A-Za-z0-9]", decoded):
                decoded = a8_to_readable_string(used_a8)
            output_text = decoded or '<unk>'
        except Exception:
            output_text = '<unk>'
    elif bitnet_tok is not None:
        try:
            n_words = int(getattr(bitnet_tok, 'n_words', 0) or 0)
            printable_ids = []
            if n_words > 0:
                limit = min(n_words, 100000)
                for i in range(limit):
                    try:
                        s = bitnet_tok.decode([i])
                    except Exception:
                        continue
                    s_stripped = s.strip()
                    if s_stripped and re.search(r"[A-Za-z0-9]", s_stripped) and len(s_stripped) <= 16:
                        printable_ids.append(i)
                if not printable_ids:
                    printable_ids = [i for i in range(min(256, n_words))]
            if printable_ids:
                mapped = [printable_ids[int(tid) % len(printable_ids)] for tid in token_ids]
            elif n_words > 0:
                mapped = [int(tid) % n_words for tid in token_ids]
            else:
                mapped = token_ids
            logger.info(f"Mapped token ids into vocab ids: {mapped}")
            # Decode mapped ids to text
            try:
                decoded = bitnet_tok.decode(mapped)
            except Exception:
                # decode each individually and join
                parts = []
                for mid in mapped:
                    try:
                        parts.append(bitnet_tok.decode([mid]))
                    except Exception:
                        parts.append('<unk>')
                decoded = ' '.join(parts)
            # If result lacks alphanumeric, try per-token neighbor probing
            if not re.search(r"[A-Za-z0-9]", decoded or "") and printable_ids:
                candidate_ids = []
                for tid in token_ids:
                    base = int(tid) % len(printable_ids)
                    found = None
                    for off in range(min(500, len(printable_ids))):
                        cand = printable_ids[(base + off) % len(printable_ids)]
                        try:
                            s = bitnet_tok.decode([cand])
                            if re.search(r"[A-Za-z0-9]", s):
                                found = cand
                                break
                        except Exception:
                            continue
                    if found is None:
                        found = printable_ids[base]
                    candidate_ids.append(found)
                try:
                    decoded = bitnet_tok.decode(candidate_ids)
                except Exception:
                    pass
            # Prefer a multi-token decoded output: decode individual mapped ids and join
            try:
                parts = [bitnet_tok.decode([mid]).strip().replace('Ġ', ' ') for mid in mapped]
                decoded = ' '.join(parts)
                decoded = re.sub(r"\s+", " ", decoded).strip()
                if not re.search(r"[A-Za-z0-9]", decoded):
                    decoded = a8_to_readable_string(used_a8)
                output_text = decoded
            except Exception:
                output_text = decoded
        except Exception as e:
            logger.exception("Failed to map using BitNet tokenizer: %s", e)
            output_text = decode([abs(quantum_output) % len(vocab)])
    else:
        # fallback to simple decoder
        output_text = decode([abs(quantum_output) % len(vocab)])

    logger.info(f"Generated text: '{output_text}'")
    
    logger.info("\n" + "="*60)
    logger.info("GENERATION COMPLETE")
    logger.info("="*60)
    logger.info(f"\nInput:  '{prompt}'")
    logger.info(f"Output: '{output_text}'")
    logger.info("\nNote: This is a proof-of-concept demo. In production:")
    logger.info("  - BitNet would be fully loaded with 2B parameters")
    logger.info("  - Quantum backend could target real QPU hardware")
    logger.info("  - Output would be multi-token autoregressive generation")
    logger.info("="*60 + "\n")
    
    return output_text


def main():
    """Main entry point."""
    import argparse
    parser = argparse.ArgumentParser(prog='run_chatbot_once.py')
    parser.add_argument('prompt', nargs='*', default=['hello', 'quantum'], help='Prompt words')
    parser.add_argument('--encoding', '-e', choices=['basis', 'amplitude'], default='basis', help='Encoding mode for A8')
    parser.add_argument('--num-tokens', '-n', type=int, default=4, help='Number of tokens to produce/mapping length')
    args = parser.parse_args()
    prompt = ' '.join(args.prompt)
    result = run_text_generation(prompt, encoding=args.encoding, num_tokens=args.num_tokens)
    print(f"\n🎯 FINAL OUTPUT: {result}\n")


if __name__ == '__main__':
    main()
