from importlib import import_module

NAMES = ('punctumomni', 'nextgqa', 'cgbench', 'evaomni', 'rvgbench', 'dailyomni', 'worldsense', 'omnivideobench', 'futureomni',
         'jointavbench', 'omnivideo_test', 'lvomnibench', 'avut', 'valor32k', 'mmou')


def get_benchmark(name):
    if name not in NAMES:
        raise ValueError('Unknown benchmark: ' + name)
    return import_module('.' + name, __name__)
