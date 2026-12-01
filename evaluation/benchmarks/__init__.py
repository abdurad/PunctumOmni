from importlib import import_module

NAMES = ('punctumomni', 'nextgqa', 'cgbench', 'evaomni', 'rvgbench')


def get_benchmark(name):
    if name not in NAMES:
        raise ValueError('Unknown benchmark: ' + name)
    return import_module('.' + name, __name__)
