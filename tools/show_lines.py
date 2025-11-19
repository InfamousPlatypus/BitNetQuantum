fn = r'c:\Users\mark\Documents\BitNetQuantum\tools\run_chatbot_once.py'
with open(fn, 'r', encoding='utf-8') as f:
    for i, l in enumerate(f, start=1):
        if 300 <= i <= 360:
            print(f"{i:04d}: {l.rstrip()}")
