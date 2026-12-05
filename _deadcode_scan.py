"""Static scan: unused imports and top-level defs/classes/constants with no references.

This only produces CANDIDATES. Each must be verified by hand (grep across the whole repo,
including string refs) before removal. It does not execute any module (torch-free, no Qt).
"""
import ast
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = [
    'TensorScope.py', 'tensorscope_common.py', 'tensorscope_content.py',
    'tensorscope_diagrams.py', 'tensorscope_notebook.py', 'tensorscope_operations.py',
    'tensorscope_reference.py', 'tensorscope_ui.py', 'tensorscope_variables.py',
    'tensorscope_views.py', 'tensor_widgets.py', 'verify_capture.py',
    'test_recap.py', 'test_threading.py',
]


def read(path):
    with open(path, 'r', encoding='utf-8') as fh:
        return fh.read()


def analyze(path):
    src = read(path)
    tree = ast.parse(src)

    imported = {}  # name -> (module, lineno)
    defined = {}   # name -> ('def'|'class'|'assign', lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            for a in node.names:
                local = a.asname or a.name
                if a.name != '*':
                    imported[local] = (mod, node.lineno)
        elif isinstance(node, ast.Import):
            for a in node.names:
                local = (a.asname or a.name).split('.')[0]
                imported[local] = (a.name, node.lineno)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined[node.name] = ('def/class', node.lineno)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defined[t.id] = ('assign', node.lineno)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined[node.target.id] = ('assign', node.lineno)

    # Collect all Name/attribute uses.
    used_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            pass

    # Also treat __all__ members as used.
    all_members = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == '__all__':
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                all_members.add(elt.value)
                            elif isinstance(elt, ast.Str):
                                all_members.add(elt.s)

    unused_imports = []
    raw = src  # for substring checks below
    for name, (mod, lineno) in imported.items():
        if name == 'annotations' and mod == '__future__':
            continue  # special directive, never a real unused import
        if name not in used_names and name not in all_members:
            # Distinguish truly-unused from "used only inside a string literal".
            substr = len(re.findall(r'\b' + re.escape(name) + r'\b', raw))
            unused_imports.append((lineno, name, mod, substr))

    # Defined-but-unused (top level): name not used anywhere except its own definition.
    dead = []
    for name, (kind, lineno) in defined.items():
        if name in used_names:
            continue
        if name in all_members:
            continue
        # Skip dunder / conventional public entry points by name heuristics handled later.
        dead.append((lineno, name, kind))

    return sorted(unused_imports), sorted(dead)


for rel in TARGETS:
    path = os.path.join(HERE, rel)
    if not os.path.exists(path):
        print(f"# MISSING {rel}")
        continue
    try:
        ui, dead = analyze(path)
    except SyntaxError as exc:
        print(f"# SYNTAX ERROR {rel}: {exc}")
        continue
    print(f"\n=== {rel} ===")
    if ui:
        print("  UNUSED IMPORTS:")
        for lineno, name, mod, substr in ui:
            print(f"    L{lineno}: {name} (from {mod})  [substring occurrences in file: {substr}]")
    if dead:
        print("  DEAD TOP-LEVEL DEFINITIONS:")
        for lineno, name, kind in dead:
            print(f"    L{lineno}: {kind} {name}")
    if not ui and not dead:
        print("  (clean)")