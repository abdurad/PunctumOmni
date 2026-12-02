import ast
import importlib.util
import re
import sys
from functools import lru_cache
from pathlib import Path

EXTERNAL = Path(__file__).resolve().parents[2] / 'external'


def source_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_constant(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def source_functions(path, names):
    return _source_functions(path, tuple(sorted(names)))


@lru_cache(maxsize=32)
def _source_functions(path, names):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {'re': re, 'ast': ast}
    exec(compile(tree, str(path), 'exec'), scope)
    return scope
