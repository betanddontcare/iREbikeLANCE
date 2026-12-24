"""
Own strategies: every file in backend/own_strategies with a class derived from simulator.strategies.Strategy.
"""

import importlib.util
import inspect
import os
import traceback

from simulator.strategies import Strategy

OWN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'own_strategies')


def list_own(folder=None):
    """Names of own strategies: files without the extension."""
    folder = folder or OWN_DIR
    if not os.path.isdir(folder):
        return []
    return sorted(name[:-3] for name in os.listdir(folder) if name.endswith('.py') and not name.startswith('_'))


def describe_own(folder=None):
    """Every own strategy with its name and description, or with the reason why it does not work."""
    described = []
    for name in list_own(folder):
        try:
            strategy = load_own(name, None, None, folder=folder)
            text = inspect.cleandoc(type(strategy).__doc__ or '').split('\n\n')[0].replace('\n', ' ')
            title = strategy.name if strategy.name != Strategy.name else name
            described.append({'id': name, 'name': title, 'description': text})
        except ValueError as error:
            described.append({'id': name, 'name': name, 'error': str(error)})
    return described


def load_own(name, model, goals, seed=0, folder=None):
    """The strategy from the file with the given name. The file is read every time, so changes work at once.

    Before the start the strategy gets `model` (the demand model), `goals` and `seed`.
    """
    folder = folder or OWN_DIR
    if name not in list_own(folder):
        raise ValueError(f"There is no strategy '{name}' in {folder}")
    path = os.path.join(folder, f'{name}.py')
    module = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location(f'own_strategies_{name}', path))
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise ValueError(explain(name, error, folder)) from error
    found = [value for value in vars(module).values()
             if isinstance(value, type) and issubclass(value, Strategy) and value.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError(f"The file {name}.py must have exactly one class derived from Strategy, not {len(found)}")
    try:
        strategy = found[0]()
    except Exception as error:
        raise ValueError(explain(name, error, folder)) from error
    strategy.model, strategy.goals, strategy.seed = model, goals, seed
    return strategy


def explain(name, error, folder=None):
    """What happened in the strategy and in which line of its file."""
    path = os.path.join(folder or OWN_DIR, f'{name}.py')
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == path]
    line = error.lineno if isinstance(error, SyntaxError) else lines[-1] if lines else None
    where = f' (line {line} of {name}.py)' if line else ''
    return f"The strategy '{name}' does not work: {type(error).__name__}: {error}{where}"
