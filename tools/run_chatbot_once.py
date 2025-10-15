"""CLI runner for a single-shot or interactive chatbot-style call.

Usage examples:
  .\.venv\Scripts\python.exe tools\run_chatbot_once.py --text "hello"
  .\.venv\Scripts\python.exe tools\run_chatbot_once.py --interactive

This script logs progress (entering quantum loop, encoding, etc.) and prints a JSON result.
"""
import argparse
import json
import logging
import sys
from typing import Optional
import os
import re

import numpy as np

from classical_backbone.bitnet_loader import load_bitnet_weights, bitlinear_forward, BitNetConfig
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz
from quantum_accelerator.backends import SimulatorBackend


logger = logging.getLogger("run_chatbot_once")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)


def run_pipeline(text: Optional[str], features: Optional[list], args) -> dict:
    logger.info("Starting pipeline")
    # Prepare placeholders for input; we may build numeric features using a tokenizer after loading weights
    raw_text = None
    if text is not None:
        logger.info("Received text input (will tokenize after loading weights)")
        raw_text = text
        x = None
    elif features is not None:
        logger.info("Preparing numeric features")
        arr = np.asarray(features, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x = arr
    else:
        raise ValueError("Either text or features must be provided")

    cfg = BitNetConfig(
        proj_dim=args.proj_dim,
        quant_method=args.quant_method,
        quant_threshold=args.quant_threshold,
        quant_strategy=args.quant_strategy,
    )

    logger.info("Loading BitNet weights/wrapper (path=%s)", args.model_path)
    weights = load_bitnet_weights(args.model_path if args.model_path else None, config=cfg)

    used_tokenizer = None
    used_encoded_tokens = None
    # If we received raw text, try to convert it to numeric features using a tokenizer.
    if raw_text is not None:
        # Try to locate a tokenizer on the loaded weights
        tok = getattr(weights, "tokenizer", None)
        toy_tok = None

        if tok is None:
            # Try to import a built-in BitNet tokenizer class if available
            try:
                from BitNet.gpu.tokenizer import Tokenizer as BitNetTokenizer  # type: ignore
                # If a tokenizer model file is available via env, use that; otherwise look in the repo
                tk_path = os.environ.get("BITNET_TOKENIZER_PATH")
                if not tk_path:
                    # default candidate path relative to repo root
                    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
                    candidate = os.path.join(repo_root, "BitNet", "gpu", "tokenizer.model")
                    if os.path.isfile(candidate):
                        tk_path = candidate
                if tk_path and os.path.isfile(tk_path):
                    tok = BitNetTokenizer(tk_path)
            except Exception:
                tok = None

        if tok is None:
            # Fallback toy tokenizer: byte-level encode/decode
            class ToyTokenizer:
                def encode(self, s, bos=False, eos=False):
                    return list(s.encode("utf-8"))

                def decode(self, ids):
                    try:
                        b = bytes([int(i) % 256 for i in ids])
                        return b.decode("utf-8", errors="replace")
                    except Exception:
                        return "".join(chr(int(i) % 256) for i in ids)

            toy_tok = ToyTokenizer()
            tok = toy_tok

        # Encode and build a fixed-length numeric feature vector of length proj_dim
        try:
            tks = tok.encode(raw_text, bos=False, eos=False) if hasattr(tok, 'encode') else list(raw_text.encode('utf-8'))
        except TypeError:
            # some tokenizers require explicit bos/eos flags; try without
            tks = tok.encode(raw_text)
        except Exception:
            tks = list(raw_text.encode('utf-8'))

        # remember the encoded token sequence for later decoding mapping
        try:
            used_encoded_tokens = list(tks)
        except Exception:
            used_encoded_tokens = None

        # Create numeric vector by taking first proj_dim token ids and padding with zeros
        pd = int(cfg.proj_dim)
        tks_arr = np.asarray(tks, dtype=int)
        if tks_arr.size < pd:
            pad = np.zeros(pd - tks_arr.size, dtype=float)
            feat = np.hstack([tks_arr.astype(float), pad])
        else:
            feat = tks_arr[:pd].astype(float)
        x = feat.reshape(1, -1)
    # remember tokenizer used for encoding so we can decode later
    used_tokenizer = tok

    logger.info("Computing A8 activations")
    a8 = bitlinear_forward(weights, x, config=cfg)
    logger.info("A8 (quantized) = %s", a8.tolist())

    logger.info("Encoding A8 into qutrit prep circuits")
    prep = encode_data_to_qutrits(a8, return_circuits=True)

    num_qutrits = max(1, a8.shape[1] // 8)
    logger.info("Attaching PQC ansatz: num_qutrits=%d num_layers=%d", num_qutrits, args.num_layers)
    circuits = []
    for p in prep:
        qc = create_pqc_ansatz(p, num_qutrits=num_qutrits, num_layers=args.num_layers, params=None)
        circuits.append(qc)

    logger.info("Entering quantum loop: running %d circuit(s) on backend (shots=%d)", len(circuits), args.shots)
    backend = SimulatorBackend()
    results = backend.run_circuit(circuits, shots=args.shots)
    logger.info("Quantum execution finished")

    # Prepare output
    out = {
        "a8": a8.tolist(),
        "num_qutrits": num_qutrits,
        "results": [],
    }
    for r in results:
        # Try to extract counts or statevector
        try:
            if hasattr(r, "data"):
                out["results"].append({"statevector_norm": float(np.linalg.norm(r.data))})
            elif isinstance(r, dict):
                out["results"].append({"counts": r})
            else:
                out["results"].append({"raw": str(r)})
        except Exception:
            out["results"].append({"raw": str(r)})

    logger.info("Pipeline complete — printing JSON result")
    # Attempt to convert the A8 / quantum outputs back to text using multiple token ids.
    def a8_to_token_ids(a8_row, num_tokens: int = 2):
        # a8_row is a sequence of {-1,0,1}. Map to digits 0..2 by adding 1 and interpret as base-3 per chunk.
        arr = np.asarray(a8_row, dtype=int).ravel()
        L = arr.size
    num_tokens = max(1, min(8, int(num_tokens)))
        # split into roughly equal chunks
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
                    # pad with zeros (maps to -1 ternary)
                    digits = np.concatenate([digits, np.zeros(chunk_size - digits.size, dtype=int)])
            tid = 0
            for d in digits:
                tid = tid * 3 + int(d)
            tids.append(int(tid))
        return tids

    token_ids = a8_to_token_ids(a8[0], num_tokens=args.num_tokens if hasattr(args, 'num_tokens') else 2)
    decoded_text = None

    # Prefer the tokenizer used for encoding, then any tokenizer attached to weights, then a generator
    try:
        tok_dec = used_tokenizer or getattr(weights, "tokenizer", None)
        gen = getattr(weights, "generate", None) or getattr(weights, "decode", None)
        if tok_dec is not None and hasattr(tok_dec, "decode"):
            try:
                # Prefer mapping into the full tokenizer vocabulary so outputs can be novel.
                n_words = int(getattr(tok_dec, 'n_words', 0) or 0)
                if n_words > 0:
                    # map each quantum token id into [0, n_words)
                    mapped = [int(tid) % n_words for tid in token_ids]
                elif used_encoded_tokens:
                    mapped = [used_encoded_tokens[int(tid) % len(used_encoded_tokens)] for tid in token_ids]
                else:
                    mapped = token_ids
                decoded_text = tok_dec.decode(mapped)
            except Exception:
                pieces = []
                for tid in token_ids:
                    try:
                        if n_words > 0:
                            mid = int(tid) % n_words
                            pieces.append(tok_dec.decode([mid]))
                        elif used_encoded_tokens:
                            mid = used_encoded_tokens[int(tid) % len(used_encoded_tokens)]
                            pieces.append(tok_dec.decode([mid]))
                        else:
                            mid = int(tid) % int(getattr(tok_dec, 'n_words', 256))
                            pieces.append(tok_dec.decode([mid]))
                    except Exception:
                        pieces.append(f"<token:{tid}>")
                decoded_text = " ".join(pieces)
            # Ensure at least one printable/alphanumeric word in the decoded text.
            try:
                if not re.search(r"[A-Za-z0-9]", decoded_text or ""):
                    # probe tokenizer vocab near mapped token ids to find word-like tokens
                    probe_limit = min(2000, n_words) if n_words > 0 else 256
                    found = None
                    if n_words > 0:
                        # For each token position, search forward in the vocab for a candidate that decodes to a word
                        candidate_ids = []
                        for tid in token_ids:
                            start = int(tid) % n_words
                            found_id = None
                            for off in range(min(probe_limit, n_words)):
                                cand = (start + off) % n_words
                                try:
                                    s = tok_dec.decode([int(cand)])
                                    if re.search(r"[A-Za-z0-9]", s):
                                        found_id = int(cand)
                                        break
                                except Exception:
                                    continue
                            if found_id is not None:
                                candidate_ids.append(found_id)
                        if candidate_ids:
                            try:
                                decoded_text = tok_dec.decode(candidate_ids)
                                found = decoded_text
                            except Exception:
                                found = None
                    else:
                        # fallback: probe used_encoded_tokens if available
                        if used_encoded_tokens:
                            pool_len = len(used_encoded_tokens)
                            for tid in token_ids:
                                start = int(tid) % pool_len
                                for off in range(min(pool_len, probe_limit)):
                                    cand = used_encoded_tokens[(start + off) % pool_len]
                                    try:
                                        s = tok_dec.decode([int(cand)])
                                        if re.search(r"[A-Za-z0-9]", s):
                                            found = s
                                            break
                                    except Exception:
                                        continue
                                if found:
                                    break
                    if found:
                        decoded_text = found
            except Exception:
                # if probing fails, silently continue with whatever decoded_text is
                pass
        elif callable(gen):
            try:
                decoded_text = gen(token_ids) if gen.__code__.co_argcount == 1 else gen([token_ids])
                if isinstance(decoded_text, (list, tuple)):
                    decoded_text = decoded_text[0]
            except Exception:
                decoded_text = None
    except Exception:
        decoded_text = None

    if decoded_text is None:
        # Fall back to byte-decoding each token id to produce visible text
        pieces = []
        for tid in token_ids:
            try:
                b = bytes([tid % 256])
                pieces.append(b.decode('utf-8', errors='replace'))
            except Exception:
                pieces.append(f"\uFFFD")
        decoded_text = "".join(pieces)

    out["token_ids"] = token_ids
    out["decoded_text"] = decoded_text
    print(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=str, help="Input text to encode")
    p.add_argument("--features", nargs="+", type=float, help="Numeric features")
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--num-layers", dest="num_layers", type=int, default=1)
    p.add_argument("--proj-dim", dest="proj_dim", type=int, default=8)
    p.add_argument("--quant-method", dest="quant_method", type=str, default="threshold")
    p.add_argument("--quant-threshold", dest="quant_threshold", type=float, default=0.33)
    p.add_argument("--quant-strategy", dest="quant_strategy", type=str, default="per-row")
    p.add_argument("--num-tokens", dest="num_tokens", type=int, default=2, help="Number of token ids to decode from A8 (1-4)")
    p.add_argument("--model-path", type=str, dest="model_path", help="Path to GGUF or BitNet package")
    p.add_argument("--interactive", action="store_true", help="Start interactive prompt")
    args = p.parse_args()

    if args.interactive:
        logger.info("Entering interactive mode. Type text and enter. Ctrl-C to exit.")
        try:
            while True:
                text = input("> ")
                if not text:
                    continue
                run_pipeline(text, None, args)
        except (KeyboardInterrupt, EOFError):
            logger.info("Exiting interactive mode")
            return
    else:
        run_pipeline(args.text, args.features, args)


if __name__ == "__main__":
    main()
