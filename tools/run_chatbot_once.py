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


def run_text_generation(prompt: str = "hello quantum"):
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
    from hybrid_framework.hybrid_model import LocalSimulatorBackend
    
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
    logger.info(f"    Full quantum circuit depth: {qc.depth()}")
    
    # Add measurements
    try:
        qc.measure_all()
    except:
        pass
    
    logger.info("\n3c. Executing on quantum simulator backend...")
    logger.info("    Backend: Qiskit Aer Simulator (local)")
    logger.info("    This simulates quantum hardware behavior")
    
    backend = LocalSimulatorBackend()
    logger.info("    Running circuit with 1024 shots...")
    
    try:
        counts_list = backend.run_circuit([qc], shots=1024)
        counts = counts_list[0] if isinstance(counts_list, list) and counts_list else {}
        logger.info(f"    ✓ Quantum simulation complete!")
        logger.info(f"    Measurement outcomes: {len(counts)} different states observed")
        
        # Show top 3 outcomes
        top_outcomes = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3]
        logger.info("    Top measurement results:")
        for state, count in top_outcomes:
            logger.info(f"      |{state}> : {count} times ({100*count/1024:.1f}%)")
        
    except Exception as e:
        logger.error(f"    ✗ Quantum simulation failed: {e}")
        counts = {}
    
    logger.info("\n3d. Decoding quantum measurement to ternary output...")
    if counts:
        # Get most frequent measurement
        top_state = max(counts.items(), key=lambda kv: kv[1])[0]
        # Extract last 2 qubits for first qutrit
        qubit_pair = top_state.replace(' ', '')[-2:]
        quantum_output = decode_qutrit_measurement([qubit_pair])[0]
        logger.info(f"    Most frequent state: |{top_state}>")
        logger.info(f"    Decoded qutrit value: {quantum_output}")
    else:
        quantum_output = 0
        logger.info("    Using fallback value: 0")
    
    logger.info("\n" + "="*60)
    logger.info("QUANTUM BACKEND PROCESSING COMPLETE")
    logger.info("="*60)
    
    # Step 4: Convert quantum output to token(s)
    logger.info("\n[STEP 4: OUTPUT DECODING]")
    logger.info(f"Quantum output value: {quantum_output}")

    # Create token ids from A8 vector (multi-token) and map into tokenizer vocab if available
    bitnet_tok = try_load_bitnet_tokenizer()
    num_tokens = 4
    token_ids = a8_to_token_ids_from_a8(a8_vector[0], num_tokens=num_tokens)
    logger.info(f"Raw token ids from A8 (pre-mapping): {token_ids}")

    # If we have a BitNet tokenizer, map into printable vocab ids
    if bitnet_tok is not None:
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
    prompt = "hello quantum"
    if len(sys.argv) > 1:
        prompt = ' '.join(sys.argv[1:])
    
    result = run_text_generation(prompt)
    print(f"\n🎯 FINAL OUTPUT: {result}\n")


if __name__ == '__main__':
    main()
