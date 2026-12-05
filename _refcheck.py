"""For each flagged name, count word-occurrences across all .py files (excluding the
definition file) and print every match line, so genuinely-dead symbols are obvious.
"""
import ast, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
PY = [f for f in os.listdir(HERE) if f.endswith('.py')]

# (file, name) pairs flagged by _deadcode_scan.py
FLAGGED = [
    ('tensorscope_common.py', 'contrast_ratio'),
    ('tensorscope_common.py', 'formula_block'),
    ('tensorscope_common.py', 'part_label'),
    ('tensorscope_common.py', 'shape'),
    ('tensorscope_common.py', 'shape_line'),
    ('tensorscope_common.py', 'approx'),
    ('tensorscope_common.py', 'approx_share'),
    ('tensorscope_common.py', 'token_labels'),
    ('tensorscope_common.py', 'axes_for'),
    ('tensorscope_common.py', 'replace_in'),
    ('tensorscope_common.py', 'bullets'),
    ('tensorscope_common.py', 'head_slice'),
    ('tensorscope_common.py', 'embedding_row'),
    ('tensorscope_common.py', 'head_count'),
    ('tensorscope_common.py', 'observed_line'),
    ('tensorscope_common.py', 'described_line'),
    ('tensorscope_common.py', 'evidence_edge_rules'),
    ('tensorscope_common.py', 'EvidenceLegend'),
    ('tensorscope_common.py', 'RoleLegend'),
    ('tensorscope_common.py', 'badged'),
    ('tensorscope_common.py', 'PipelineNavigator'),
    ('tensorscope_common.py', 'FlowDiagram'),
    ('tensorscope_common.py', 'MiniHeatmap'),
    ('tensorscope_common.py', 'Card'),
    ('tensorscope_common.py', 'Disclosure'),
    ('tensorscope_common.py', 'PhaseBadge'),
    ('tensorscope_common.py', 'token_table'),
    ('tensorscope_common.py', 'read_only_table'),
    ('tensorscope_common.py', 'StepReveal'),
    ('tensorscope_common.py', 'PredictCheck'),
    ('tensorscope_common.py', 'AnnotatedValueRow'),
    ('tensorscope_common.py', 'ResponseTextView'),
    ('tensorscope_common.py', 'BandedTokenStrip'),
    ('tensorscope_common.py', 'StageStack'),
    ('tensorscope_common.py', 'StageProgress'),
    ('tensorscope_common.py', 'ChapterProgress'),
    ('tensorscope_common.py', 'ContentsButton'),
    ('tensorscope_common.py', 'PassTimeline'),
    ('tensorscope_common.py', 'AnchoredScrollPage'),
    ('tensorscope_content.py', 'GenerationDecision'),
    ('tensorscope_content.py', 'display_spelling'),
    ('tensorscope_content.py', 'what_we_know'),
    ('tensorscope_content.py', 'learn_facts'),
    ('tensorscope_operations.py', 'build_overview'),
    ('tensorscope_variables.py', 'EquationRow'),
    ('tensorscope_variables.py', 'VariablePanel'),
    ('tensor_widgets.py', 'AttentionExplorer'),
]

def read(p):
    with open(p, encoding='utf-8') as fh:
        return fh.read()

# Build per-file line lists.
lines = {f: read(f).splitlines() for f in PY}

for deffile, name in FLAGGED:
    pat = re.compile(r'\b' + re.escape(name) + r'\b')
    other = []  # references outside the definition file
    for f in PY:
        if f == deffile:
            continue
        for i, ln in enumerate(lines[f], 1):
            if pat.search(ln):
                other.append((f, i, ln.strip()))
    if other:
        continue  # has real references -> not dead
    print(f"### DEAD-CANDIDATE: {name}  (defined in {deffile})  ->  0 references outside its file")
    for f, i, ln in other:
        print(f"    {f}:{i}: {ln[:100]}")