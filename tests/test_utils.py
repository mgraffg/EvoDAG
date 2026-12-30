# Copyright 2016 Mario Graff Guerrero

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import numpy as np


def test_parameter_grid_results():
    from EvoDAG.utils import RandomParameterSearch
    a = RandomParameterSearch()
    assert len([x for x in a]) == 1468


def test_process_params():
    from EvoDAG.utils import RandomParameterSearch
    from EvoDAG import EvoDAG
    rs = RandomParameterSearch(npoints=1)
    args = [x for x in rs][0]
    evo = EvoDAG(**rs.process_params(args))
    params = evo.get_params()
    for k, v in args.items():
        if k in params:
            if k == 'generations':
                v = np.inf
            print(k, v, params[k])
            if isinstance(v, list):
                for a, b in zip(v, params[k]):
                    assert a == b.__name__
            elif hasattr(params[k], '__name__'):
                assert v == params[k].__name__
            else:
                assert v == params[k]


def test_random_parameter_search_len():
    from itertools import product
    from EvoDAG.utils import RandomParameterSearch
    params = {'a': [1, 2, 3],
              'b': [-1, -2],
              'c': ['a', 'b', 'c', 'd', 'e']}
    rs = RandomParameterSearch(params=params)
    params = sorted(params.items())
    a = product(*[x[1] for x in params])
    assert len([x for x in a]) == len(rs)


def test_random_parameter_search_getitem():
    from itertools import product
    from EvoDAG.utils import RandomParameterSearch
    params = {'a': [1, 2, 3],
              'b': [-1, -2],
              'c': ['a', 'b', 'c', 'd', 'e']}
    rs = RandomParameterSearch(params=params)
    params = sorted(params.items())
    a = product(*[x[1] for x in params])
    for k, v in enumerate(a):
        v1 = [x[1] for x in sorted(rs[k].items())]
        print(v, v1)
        assert np.all([x == y for x, y in zip(v, v1)])

    
def test_params():
    from EvoDAG.utils import RandomParameterSearch
    rs = RandomParameterSearch(npoints=734)
    l = np.unique([x['random_generations'] for x in rs])
    assert len(l) == 2
    l = np.unique([x['population_class'] for x in rs])
    assert len(l) == 2


def test_iter_params():
    from EvoDAG.utils import RandomParameterSearch
    params = dict(popsize=[100, 1000],
                  population_class=['SteadyState'],
                  early_stopping_rounds=[50, 1000])
    rs = RandomParameterSearch(params=params, npoints=5)
    args = [x for x in rs]
    assert len(args) == 4


def test_iter_params_repeated_draw_large_space(monkeypatch):
    """A repeated draw is redrawn also when the space is larger than int32 (Windows)."""
    from EvoDAG.utils import RandomParameterSearch
    rs = RandomParameterSearch(npoints=3)
    assert len(rs) > np.iinfo(np.int32).max
    # every first draw is the same point, so the redraw is used
    monkeypatch.setattr(np.random, 'uniform', lambda low, high: 0.0)
    assert len([x for x in rs]) == 3


def test_constraints():
    from EvoDAG.utils import RandomParameterSearch
    params = dict(popsize=[100, 1000],
                  population_class=['Generational',
                                    'SteadyState'],
                  early_stopping_rounds=[50, 1000])
    rs = RandomParameterSearch(params=params, npoints=32)
    args = [x for x in rs if x['population_class'] == 'Generational']
    assert len(args) == 2


def test_constraints2():
    from EvoDAG.utils import RandomParameterSearch
    params = dict(popsize=[100, 1000],
                  population_class=['Generational',
                                    'SteadyState'],
                  early_stopping_rounds=[100, 1000])
    rs = RandomParameterSearch(params=params, npoints=32, training_size=70)
    args = [x for x in rs if x['population_class'] == 'Generational']
    assert len(args) == 1


def test_popsize_constraint():
    from EvoDAG.utils import RandomParameterSearch
    params = dict(popsize=[100, 1000],
                  population_class=['Generational',
                                    'SteadyState'],
                  early_stopping_rounds=[100, 1000])
    rs = RandomParameterSearch(params=params, npoints=32, training_size=70)
    popsize = [x['popsize'] for x in rs]
    r = [x for x in popsize if x > 70]
    assert len(r) == 0


def test_inputs_vec():
    from test_root import X, cl
    from EvoDAG.utils import Inputs
    D = []
    for x, y in zip(X, cl):
        a = {}
        a['vec'] = x.tolist()
        a['klass'] = int(y)
        D.append(a)
    inputs = Inputs()
    X, y = inputs.read_data_json_vec(None, D)


def test_inputs_vecsize():
    from test_root import X, cl
    from EvoDAG.utils import Inputs
    D = []
    for x, y in zip(X, cl):
        a = {}
        a['vec'] = [[k, v] for k, v in enumerate(x)]
        a['klass'] = int(y)
        a['vecsize'] = len(x)
        D.append(a)
    inputs = Inputs()
    X, y = inputs.read_data_json_vec(None, D)


def test_inputs():
    from test_root import X, cl
    from EvoDAG.utils import Inputs
    D = []
    for x, y in zip(X, cl):
        a = {k: v for k, v in enumerate(x)}
        a['klass'] = int(y)
        a['num_terms'] = len(x)
        D.append(a)
    inputs = Inputs()
    X, y = inputs.read_data_json(None, D)
    


# review fix-3 (#107, #108): the indices of the search space must not depend
# on the 32-bit default integers of Windows (EvoDAG-params failed there)

def _search_digest(configurations):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(configurations, sort_keys=True)
                          .encode()).hexdigest()


def test_random_parameter_search_sequence_is_pinned():
    # recorded with the code before the fix; the draws must not change
    # the space is read from its file: other tests change the PARAMS global
    import json
    import os
    import EvoDAG
    from EvoDAG.utils import RandomParameterSearch
    fname = os.path.join(os.path.dirname(EvoDAG.__file__), 'conf',
                         'parameter_values.json')
    with open(fname) as fpt:
        space = json.load(fpt)
    rs = RandomParameterSearch(params=space, npoints=20,
                               training_size=1000, seed=3)
    assert len(rs) == 13045963161600
    big = [c for c in rs]
    assert [(c['popsize'], c['Add']) for c in big[:3]] == [
        (1000, 10), (500, 2), (200, 10)]
    assert _search_digest(big) == (
        'c52ea2f6fe525e6583cb8d24b642d03d10d52acb69c566968478dce7051fe4d0')
    # a small space, where the draws collide and randint is used
    small = [c for c in RandomParameterSearch(
        params={'a': [1, 2, 3], 'b': ['x', 'y', 'z', 'w']}, npoints=12,
        training_size=1000, seed=0)]
    assert [(c['a'], c['b']) for c in small] == [
        (2, 'w'), (3, 'y'), (1, 'w'), (3, 'z'), (1, 'z'), (2, 'y'),
        (3, 'w'), (1, 'x'), (2, 'z'), (3, 'x'), (2, 'x'), (1, 'x')]


def test_random_parameter_search_beyond_32_bits(monkeypatch):
    # every draw of uniform is the same, so randint is called with the size
    # of a space larger than 2**32; randint must be asked for 64 bits, which
    # is what fails on Windows when the default integer (32 bits) is used
    import numpy as np
    from EvoDAG.utils import RandomParameterSearch
    params = {'p%02d' % i: list(range(3)) for i in range(25)}
    rs = RandomParameterSearch(params=params, npoints=4, training_size=1000,
                               seed=0)
    assert len(rs) == 3 ** 25 and len(rs) > 2 ** 32
    randint = np.random.randint
    calls = []

    def strict_randint(high, *args, dtype=int, **kwargs):
        calls.append(high)
        if dtype is int or np.dtype(dtype).itemsize < 8:
            # what Windows does with the default integer
            if high > np.iinfo(np.int32).max:
                raise ValueError('high is out of bounds for int32')
        return randint(high, *args, dtype=dtype, **kwargs)
    monkeypatch.setattr(np.random, 'uniform', lambda a, b: b * 0.75)
    monkeypatch.setattr(np.random, 'randint', strict_randint)
    configurations = [c for c in rs]
    assert len(configurations) == 4
    assert calls and all(h == 3 ** 25 for h in calls)
    for c in configurations:
        assert set(c) == set(params)
    # an index beyond 2**32 decomposes into the parameter choices
    key = 3 ** 25 - 1
    assert rs[key] == {k: 2 for k in params}
    assert rs[np.uint64(key)] == rs[key]


def test_process_params_powmul():
    from EvoDAG.utils import RandomParameterSearch
    from EvoDAG.base import function_registry, OPT_IN_FUNCTIONS
    from EvoDAG.node import PowMul, Add, Mul
    from EvoDAG import EvoDAG
    from test_command_line import default_nargs
    default = EvoDAG()._function_set
    assert PowMul not in default
    assert OPT_IN_FUNCTIONS == [PowMul]
    assert function_registry() == list(default) + [PowMul]
    try:
        args = RandomParameterSearch.process_params(
            {"PowMul": 5, "Mul": 2, "Add": True, "popsize": 10})
        assert args["function_set"] == [Add, Mul, PowMul]
        assert PowMul.nargs == 5
        assert args["popsize"] == 10
        args = RandomParameterSearch.process_params({"PowMul": 0, "Add": 3})
        assert args["function_set"] == [Add]
        args = RandomParameterSearch.process_params({"PowMul": True})
        assert args["function_set"] == [PowMul]
        assert RandomParameterSearch.process_params({}) == {}
        # the order of an existing configuration is unchanged
        names = [f.__name__ for f in default]
        args = RandomParameterSearch.process_params({k: True for k in reversed(names)})
        assert args["function_set"] == list(default)
    finally:
        default_nargs()


def test_init_powmul():
    from EvoDAG import RGP, EvoDAG
    from EvoDAG.node import PowMul
    from test_command_line import default_nargs
    try:
        default = RGP.init().function_set
        assert PowMul not in default
        evo = RGP.init(PowMul=5)
        assert evo.function_set == default + [PowMul]
        assert PowMul.nargs == 5
        assert RGP.init(classifier=False).function_set == RGP.init(classifier=False, PowMul=0).function_set
        assert PowMul not in EvoDAG()._function_set
    finally:
        default_nargs()
