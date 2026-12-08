"""Build the short-formula corpus from the normalized IM2LATEX formula list."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
URL = "https://im2markup.yuntiandeng.com/data/im2latex_formulas.norm.lst"
COMMANDS = set("""
frac sqrt sum prod int infty partial nabla lim sin cos tan log exp min max
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
lambda mu nu xi pi rho sigma tau phi varphi chi psi omega
Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega
left right langle rangle lbrace rbrace cdot times pm mp leq geq neq approx
equiv sim simeq propto to rightarrow leftarrow in subset cup cap
ell hbar prime cdots ldots dots mathrm mathbf mathcal bar hat tilde vec
overline dot ddot quad qquad
""".split())


def compact(raw):
    """Preserve a delimiter between a control word and an immediately following letter."""
    parts = raw.strip().split()
    output = []
    previous_word = False
    for token in parts:
        if token.startswith('\\'):
            if token[1:] not in COMMANDS:
                return None
        elif not re.fullmatch(r"[a-zA-Z0-9_+^{}.,()=|*/:!'<>\[\]-]+", token):
            return None
        if previous_word and token[0].isalpha():
            output.append(' ')
        output.append(token)
        previous_word = token.startswith('\\')
    formula = ''.join(output)
    if not 6 <= len(formula) <= 62:
        return None
    level = 0
    for char in formula:
        level += (char == '{') - (char == '}')
        if level < 0:
            return None
    return formula if level == 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    source = args.source or ROOT / 'im2latex_formulas.norm.lst'
    if not source.exists():
        urlretrieve(URL, source)
    raw = source.read_bytes()
    rows = raw.decode().splitlines()
    formulas = {f for line in rows if (f := compact(line))}
    splits = {'train': [], 'validation': [], 'test': []}
    for formula in sorted(formulas):
        bucket = int(hashlib.sha256(formula.encode()).hexdigest()[:8], 16) % 100
        name = 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'
        splits[name].append(formula)
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    for name, values in splits.items():
        (folder / f'{name}.txt').write_text('\n'.join(values) + '\n')
    info = {'source': URL, 'source_sha256': hashlib.sha256(raw).hexdigest(),
            'source_lines': len(rows), 'split_sizes': {k: len(v) for k,v in splits.items()}}
    (folder / 'provenance.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    main()
