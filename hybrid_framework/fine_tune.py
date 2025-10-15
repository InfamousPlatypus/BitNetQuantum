"""Entry point for hybrid fine-tuning (skeleton).

Usage (later): python -m hybrid_framework.fine_tune --config config.json
"""
import json
from .hybrid_model import HybridBitNetQNN
import numpy as np
from quantum_accelerator.vqa_optimizer import vqa_training_step
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # dotenv not installed; continue and rely on environment variables
    pass
import os

def main_fine_tune(config_path: str):
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    # Minimal flow: create model and run a tiny VQA training loop
    bitnet_path = os.environ.get('BITNET_PATH', cfg.get('bitnet_weights_path', 'BitNet'))
    num_qutrits = cfg.get('pqc_num_qutrits', 1)
    num_layers = cfg.get('pqc_num_layers', 1)
    try:
        from quantum_accelerator.qutrit_circuit import get_param_count
        param_count = cfg.get('pqc_param_count', get_param_count(num_qutrits, num_layers))
    except Exception:
        param_count = cfg.get('pqc_param_count', max(4, num_qutrits * num_layers * 4))
    pqc_params = np.zeros(param_count)
    model = HybridBitNetQNN(bitnet_path, pqc_params, num_layers=num_layers, num_qutrits=num_qutrits)
    # attempt to load BitNet weights (or GGUF wrapper) and attach to model
    try:
        from classical_backbone.bitnet_loader import load_bitnet_weights
        model.bitnet_weights = load_bitnet_weights(bitnet_path)
    except Exception:
        model.bitnet_weights = None

    # Tiny synthetic dataset: map three-class targets {-1,0,1}
    num_samples = 4
    X = np.random.randn(num_samples, 16)
    targets = np.random.choice([-1.0, 0.0, 1.0], size=(num_samples,))

    # Build circuits builder closure expected by vqa_training_step
    def circuits_builder(p):
        # p is a sequence of params; build per-sample circuits
        pcs = []
        a8 = model.forward_pass_classical(X)
        for i in range(len(a8)):
            prep = model._build_prep_circuit_from_a8(a8[i])
            qc = model._attach_pqc_to_prep(prep, p)
            # ensure measurement present
            try:
                qc.measure_all()
            except Exception:
                pass
            pcs.append(qc)
        return pcs

    params = np.array(pqc_params)
    # If a real BitNet/gguf wrapper is attached and provides get_A8, use its A8
    real_targets = None
    try:
        bw = getattr(model, 'bitnet_weights', None)
        if bw is not None and hasattr(bw, 'get_A8'):
            # use the same dataset X as inputs to get A8 and derive scalar targets by simple reduction
            a8 = bw.get_A8(X)
            # reduce per-sample A8 vector to a scalar (mean) and use as target
            real_targets = np.mean(a8, axis=1)
    except Exception:
        real_targets = None

    if real_targets is not None:
        targets = real_targets
        print('Using real A8-derived targets from BitNet/GGUF wrapper')
    else:
        # fallback synthetic teacher: sample random teacher param vector and run its circuits
        teacher_params = (np.random.RandomState(42).randn(len(params)) * 0.8).tolist()
        teacher_circuits = circuits_builder(teacher_params)
        teacher_counts = model.qbackend.run_circuit(teacher_circuits)
        # convert counts to scalar expectations using the optimizer helper
        try:
            from quantum_accelerator.vqa_optimizer import _expectation_from_counts
        except Exception:
            def _expectation_from_counts(c):
                return 0.0
        targets = np.array([_expectation_from_counts(c) for c in teacher_counts])
        print('Using synthetic teacher targets (fallback)')

    print('Starting tiny VQA training (params=', len(params), ', samples=', num_samples, ')')
    for step in range(30):
        params, metrics = vqa_training_step(params, circuits_builder, model.qbackend, targets, lr=0.1)
        print(f"Step {step+1}, loss={metrics['loss']:.6f}")

    print('Training finished. Final params sample:', params[:5])

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.json')
    args = p.parse_args()
    main_fine_tune(args.config)
