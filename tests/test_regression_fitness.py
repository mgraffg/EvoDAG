# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The regression measures of ``fitness_function``: RSE (default) and RAE,
the same measure on the training and on the validation part."""

import json
import os
import warnings

import numpy as np
import pytest

from EvoDAG import EvoDAG, array_utils as au
from EvoDAG.model import EvoDAG as SingleModel
from EvoDAG.node import Add


def problem(n=60, seed=0, outputs=1):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 3)
    y = [X[:, 0] * 2.0 + np.sin(X[:, 1]) + 0.1 * rng.randn(n) + k
         for k in range(outputs)]
    return X, (y[0] if outputs == 1 else y)


def engine(fitness_function=None, outputs=1, tr_fraction=0.5, **kw):
    X, y = problem(outputs=outputs)
    gp = EvoDAG(classifier=False, popsize=10, generations=2,
                multiple_outputs=outputs > 1, seed=0,
                tr_fraction=tr_fraction,
                fitness_function=fitness_function, **kw)
    gp.X = X
    gp.y = y
    return gp


def node(gp):
    "A sum of two leaves, with its fitness set"
    a = gp.random_leaf()
    b = gp.random_leaf()
    v = Add([0, 1], ytr=gp._ytr, mask=gp._mask)
    v.eval([a, b])
    assert gp._bagging_fitness.set_fitness(v)
    return v


def error_tr(y, hy, m, measure):
    "The measure on the examples of the training part, by hand"
    i = np.flatnonzero(m)
    y, hy = y[i], hy[i]
    d = y - y.mean()
    if measure == 'RAE':
        return np.fabs(y - hy).sum() / np.fabs(d).sum()
    return ((y - hy) ** 2).sum() / (d ** 2).sum()


def error_vs(y, hy, m, measure):
    """The measure on the validation part m, by hand, with the formula the
    validation fitness has always had: ``x = y * m`` and the deviations from
    ``sum(x) / len(x)`` over all the entries."""
    x = y * m
    d = x - x.sum() / x.shape[0]
    if measure == 'RAE':
        return np.fabs(x - hy * m).sum() / np.fabs(d).sum()
    return ((x - hy * m) ** 2).sum() / (d ** 2).sum()


def by_hand(gp, v, measure):
    masks, ys, hys = gp._mask, gp._y, v.hy
    if not isinstance(masks, list):
        masks, ys, hys = [masks], [ys], [hys]
    tr = np.mean([error_tr(y, hy, m, measure)
                  for y, hy, m in zip(ys, hys, masks)])
    vs = np.mean([error_vs(y, hy, 1 - m, measure)
                  for y, hy, m in zip(ys, hys, masks)])
    return -tr, -vs


@pytest.mark.parametrize('outputs', [1, 2])
@pytest.mark.parametrize('measure', ['RSE', 'RAE'])
def test_training_and_validation_fitness_by_hand(measure, outputs):
    gp = engine(fitness_function=measure, outputs=outputs)
    assert gp._fitness_function == measure
    v = node(gp)
    tr, vs = by_hand(gp, v, measure)
    np.testing.assert_allclose(v.fitness, tr, rtol=1e-12)
    np.testing.assert_allclose(v.fitness_vs, vs, rtol=1e-12)


def old_fitness_vs(base, v):
    "The regression branch of ``fitness_vs`` before RAE existed"
    mask = base._mask
    y = base.y
    hy = v.hy
    if not isinstance(mask, list):
        mask = [mask]
        y = [y]
        hy = [hy]
    fit = []
    for _mask, _y, _hy in zip(mask, y, hy):
        m = np.fabs(_mask - 1)
        x = au.mul(_y, m)
        y = au.mul(_hy, m)
        a = au.SSE(x, y)
        b = au.sq_sum(x + -au.sum(x) / x.shape[0])
        fit.append(-a / b)
    return np.mean(fit)


@pytest.mark.parametrize('outputs', [1, 2])
def test_rse_validation_is_bit_identical_to_the_old_one(outputs):
    gp = engine(outputs=outputs)
    nodes = [node(gp)] + [gp.random_leaf() for _ in range(5)]
    for v in nodes:
        assert v.fitness_vs == old_fitness_vs(gp, v)


def test_the_defaults_are_rse():
    fname = os.path.join(os.path.dirname(__file__), '..', 'EvoDAG', 'conf',
                         'default_parameters_r.json')
    with open(fname) as fpt:
        assert json.load(fpt)['fitness_function'] == 'RSE'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert EvoDAG(classifier=False)._fitness_function == 'RSE'
        assert EvoDAG.init(classifier=False)._fitness_function == 'RSE'
        assert SingleModel(classifier=False)._m._fitness_function == 'RSE'
        # classification keeps its default
        assert EvoDAG()._fitness_function == 'macro-F1'
        assert EvoDAG.init()._fitness_function == 'macro-F1'


def test_estimator_default_is_rse():
    pytest.importorskip('sklearn')
    from EvoDAG import EvoDAGRegressor
    reg = EvoDAGRegressor()
    assert reg._engine()._fitness_function == 'RSE'
    reg = EvoDAGRegressor(params={'fitness_function': 'RAE'})
    assert reg._engine()._fitness_function == 'RAE'


@pytest.mark.parametrize('name', ['ER', 'macro-F1'])
def test_a_classification_name_in_regression_is_rse(name):
    with pytest.warns(UserWarning, match='classification measure') as record:
        gp = EvoDAG(classifier=False, fitness_function=name)
    assert len(record) == 1
    assert gp._fitness_function == 'RSE'
    # a parameters file with the old "ER" still trains, with RSE
    X, y = problem()
    with pytest.warns(UserWarning, match='classification measure'):
        m = SingleModel(classifier=False, fitness_function=name, popsize=10,
                        early_stopping_rounds=10, time_limit=None)
    assert m._m._fitness_function == 'RSE'
    m.fit(X, y)
    assert np.all(np.isfinite(m.predict(X)))


def test_clone_does_not_warn_again():
    with pytest.warns(UserWarning):
        gp = EvoDAG(classifier=False, fitness_function='ER')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert gp.clone()._fitness_function == 'RSE'


@pytest.mark.parametrize('name', ['RSE', 'RAE'])
def test_a_regression_name_in_classification_raises(name):
    with pytest.raises(ValueError):
        EvoDAG(classifier=True, fitness_function=name)


def test_an_unknown_name_raises():
    with pytest.raises(AssertionError):
        EvoDAG(classifier=False, fitness_function='MSE')


def test_a_constant_training_part_is_retried():
    from EvoDAG.bagging_fitness import BaggingFitness

    class B(BaggingFitness):
        "The first mask has a constant target on its training part"
        def set_regression_mask(self, v):
            base = self._base
            base._times = getattr(base, '_times', 0) + 1
            mask = np.zeros(v.shape[0])
            if base._times == 1:
                mask[:10] = 1
            else:
                mask[5:35] = 1
            base._mask = mask

    X, _ = problem()
    y = X[:, 0].copy()
    y[:10] = 3.0
    gp = EvoDAG(classifier=False, popsize=10, generations=2)
    gp._bagging_fitness = B(base=gp)
    gp.X = X
    gp.y = y
    assert gp._times == 2
    v = node(gp)
    assert np.isfinite(v.fitness)


def test_a_constant_training_part_raises_a_clear_error():
    X = np.random.RandomState(0).randn(40, 2)
    y = np.ones(40)
    y[0] = 2.0
    gp = EvoDAG(classifier=False, popsize=10, generations=2,
                number_tries_feasible_ind=3)
    gp.X = X

    def mask(v):
        # the training part is the constant examples, the validation part
        # holds the one that differs
        m = np.ones(v.shape[0])
        m[:2] = 0
        gp._mask = m

    gp._bagging_fitness.set_regression_mask = mask
    with pytest.raises(RuntimeError, match='Unsuitable training set'):
        gp.y = y


def test_tr_fraction_one():
    X, y = problem()
    gp = EvoDAG(classifier=False, popsize=10, generations=2, tr_fraction=1)
    gp.X = X
    gp.y = y
    assert gp._mask == 1.0
    v = node(gp)
    # no validation part: the validation fitness is not computed
    assert v.fitness_vs is None
    x = y - y.mean()
    np.testing.assert_allclose(v.fitness, -((y - v.hy) ** 2).sum() / (x ** 2).sum(),
                               rtol=1e-12)
    # a constant target cannot be trained
    gp = EvoDAG(classifier=False, popsize=10, generations=2, tr_fraction=1)
    gp.X = X
    with pytest.raises(RuntimeError, match='Unsuitable training set'):
        gp.y = np.ones(X.shape[0])


def test_rae_and_rse_estimators_differ():
    pytest.importorskip('sklearn')
    from EvoDAG import EvoDAGRegressor
    rng = np.random.RandomState(1)
    X = rng.randn(200, 3)
    # heavy-tailed noise: the squared and the absolute errors rank differently
    y = X[:, 0] + X[:, 1] ** 2 + rng.standard_t(1, size=200)
    kw = dict(popsize=30, early_stopping_rounds=30, random_state=0)
    a = EvoDAGRegressor(**kw).fit(X, y)
    b = EvoDAGRegressor(params={'fitness_function': 'RAE'}, **kw).fit(X, y)
    assert not np.array_equal(a.predict(X), b.predict(X))
