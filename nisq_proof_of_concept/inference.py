"""Inference runner for the POC QNN (skeleton)."""
import argparse
import json

def run_qnn_inference(backend: str, params_path: str = None):
    print(f"Running inference on backend={backend}, params={params_path}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--backend', default='simulator')
    p.add_argument('--params', default=None)
    args = p.parse_args()
    run_qnn_inference(args.backend, args.params)
