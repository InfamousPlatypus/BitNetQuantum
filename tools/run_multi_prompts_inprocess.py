from pathlib import Path
from tools.run_chatbot_once import run_text_generation

PROMPTS = [
    "Goodbye",
    "What is Quantum?",
    "Hello",
    "Tell me a short summary of quantum computing",
]
TOKEN_COUNTS = [4, 8, 12]

# To save runtime, run these two prompts only with 4 tokens
SHORT_PROMPTS = set(["Goodbye", "What is Quantum?"])

results = []
for prompt in PROMPTS:
    ns = [4] if prompt in SHORT_PROMPTS else TOKEN_COUNTS
    for n in ns:
        print(f"\n--- RUN (in-process): prompt=\"{prompt}\" num_tokens={n} ---")
        try:
            out = run_text_generation(prompt, encoding='amplitude', num_tokens=n)
            print('Result:', repr(out))
            results.append((prompt, n, out))
        except Exception as e:
            print('Run failed:', e)
            results.append((prompt, n, None))

print('\n=== SUMMARY ===')
for prompt, n, final in results:
    print(f'Prompt: "{prompt}"  NumTokens: {n}  =>  {final}')

outf = Path(__file__).resolve().parents[1] / 'multi_prompt_results_inprocess.csv'
with open(outf, 'w', encoding='utf-8') as fh:
    fh.write('prompt,num_tokens,final_output\n')
    for prompt, n, final in results:
        fh.write(f'"{prompt}",{n},"{(final or "")}"\n')
print('\nWROTE', outf)
