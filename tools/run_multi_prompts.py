import subprocess
import shlex
from pathlib import Path

PROMPTS = [
    "Goodbye",
    "What is Quantum?",
    "Hello",
    "Tell me a short summary of quantum computing",
]
TOKEN_COUNTS = [4, 8, 12]

PY = Path(__file__).resolve().parents[1] / '.venv' / 'Scripts' / 'python.exe'
CLI = Path(__file__).resolve().parent / 'run_chatbot_once.py'

results = []
for prompt in PROMPTS:
    for n in TOKEN_COUNTS:
        # Build argv list to avoid shell quoting issues and to be robust on Windows
        argv = [str(PY), '-u', str(CLI), '--encoding', 'amplitude', '--num-tokens', str(n), prompt]
        print(f"\n--- RUN: prompt=\"{prompt}\" num_tokens={n} ---")
        try:
            proc = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=120)
            out = (proc.stdout or '') + (proc.stderr or '')
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or '') + (e.stderr or '') if hasattr(e, 'stdout') else ''
            out += '\n--- TIMEOUT ---\n'
        # Try to find the final output marker. Handle emoji variant and plain 'Output:'
        final = None
        for line in out.splitlines()[::-1]:
            if 'FINAL OUTPUT:' in line:
                final = line.split('FINAL OUTPUT:')[-1].strip()
                break
            if '🎯 FINAL OUTPUT:' in line:
                final = line.split('FINAL OUTPUT:')[-1].strip()
                break
            if line.strip().startswith('Output:'):
                final = line.split('Output:')[-1].strip().strip("'\" ")
                break
        results.append((prompt, n, final, out))
        print('Result:', repr(final))

print('\n\n=== SUMMARY ===')
for prompt, n, final, _ in results:
    print(f'Prompt: "{prompt}"  NumTokens: {n}  =>  {final}')

# Optionally write a compact CSV to repo root for easy inspection
outf = Path(__file__).resolve().parents[1] / 'multi_prompt_results.csv'
with open(outf, 'w', encoding='utf-8') as fh:
    fh.write('prompt,num_tokens,final_output\n')
    for prompt, n, final, _ in results:
        fh.write(f'"{prompt}",{n},"{(final or "")}"\n')
print('\nWROTE', outf)
