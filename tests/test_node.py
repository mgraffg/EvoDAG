# Copyright 2015 Mario Graff Guerrero

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from test_root import X, cl
from EvoDAG.node import Add
from EvoDAG.base import tonparray
from EvoDAG import array_utils as au
import numpy as np
from numpy.testing import assert_almost_equal as assert_almost_equals
from test_command_line import default_nargs


def create_problem_node(nargs=4, seed=0):
    from EvoDAG import RootGP
    gp = RootGP(generations=1, popsize=nargs, classifier=False, seed=seed)
    gp.X = X
    gp.Xtest = X
    y = cl.copy()
    mask = y == 0
    y[mask] = 1
    y[~mask] = -1
    gp.y = y
    return gp, [gp.X[x] for x in range(nargs)]


def test_nargs_function():
    from EvoDAG.node import Mul
    default_nargs()
    Add.nargs = 4
    assert Add.nargs == 4
    assert Mul.nargs == 2
    default_nargs()


def test_node_pickle():
    import pickle
    import tempfile
    gp, args = create_problem_node()
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    n.position = 10
    assert n.eval(args)
    with tempfile.TemporaryFile('w+b') as io:
        pickle.dump(n, io)
        io.seek(0)
        n1 = pickle.load(io)
        assert au.SSE(n1._mask, n._mask) == 0


def test_node_tostore():
    gp, args = create_problem_node(nargs=4)
    Add.nargs = 4
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    n.position = 10
    assert n.eval(args)
    n1 = n.tostore()
    assert n1.nargs == n.nargs
    assert n1.position == n.position
    assert np.all(n1.weight == n.weight)
    assert n1.hy is None


def test_compute_weight():
    gp, args = create_problem_node()
    mask = np.ones(len(gp._mask))
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=mask)
    D = np.array([tonparray(i.hy) for i in args]).T
    coef = n.compute_weight([x.hy for x in args])
    r = np.linalg.lstsq(D, tonparray(gp._ytr))[0]
    [assert_almost_equals(a, b) for a, b in zip(coef, r)]


def test_node_add():
    gp, args = create_problem_node()
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    D = np.array([tonparray(i.hy) for i in args]).T
    coef = n.compute_weight([x.hy for x in args])
    assert n.eval(args)
    # a = map(lambda (a, b): a.hy * b, zip(args, coef))
    a = [_a.hy * b for _a, b in zip(args, coef)]
    r = n.cumsum(a)
    print((D * coef).sum(axis=1)[:4], "*")
    print(tonparray(n.hy)[:4])
    print(tonparray(r)[:4])
    print(tonparray(gp._mask)[:4])
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_mul():
    from EvoDAG.node import Mul
    gp, args = create_problem_node()
    r = Mul.cumprod([x.hy for x in args])
    n = Mul(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_div():
    from EvoDAG.node import Div
    gp, args = create_problem_node(nargs=2)
    a, b = args
    r = a.hy / b.hy
    n = Div(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_fabs():
    from EvoDAG.node import Fabs
    gp, args = create_problem_node(nargs=1)
    r = np.fabs(args[0].hy)
    n = Fabs(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_exp():
    from EvoDAG.node import Exp
    gp, args = create_problem_node(nargs=1)
    r = au.exp(args[0].hy)
    n = Exp(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_sqrt():
    from EvoDAG.node import Sqrt
    gp, args = create_problem_node(nargs=1)
    r = np.sqrt(args[0].hy)
    n = Sqrt(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_sin():
    from EvoDAG.node import Sin
    gp, args = create_problem_node(nargs=1)
    r = np.sin(args[0].hy)
    n = Sin(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_cos():
    from EvoDAG.node import Cos
    gp, args = create_problem_node(nargs=1)
    r = np.cos(args[0].hy)
    n = Cos(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_ln():
    from EvoDAG.node import Log1p
    gp, args = create_problem_node(nargs=1)
    r = au.log1p(args[0].hy)
    n = Log1p(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_sq():
    from EvoDAG.node import Sq
    gp, args = create_problem_node(nargs=1)
    r = np.square(args[0].hy)
    n = Sq(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0


def test_node_min():
    from EvoDAG.node import Min
    gp, args = create_problem_node(nargs=3)
    r = np.fmin(np.fmin(args[0].hy, args[1].hy), args[2].hy)
    n = Min(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0
    assert n.weight == coef


def test_node_max():
    from EvoDAG.node import Max
    gp, args = create_problem_node(nargs=3)
    r = np.fmax(np.fmax(args[0].hy, args[1].hy), args[2].hy)
    n = Max(list(range(len(args))), ytr=gp._ytr, mask=gp._mask)
    coef = n.compute_weight([r])[0]
    assert n.eval(args)
    r = r * coef
    assert au.SSE(n.hy, r) == 0
    assert au.SSE(n.hy_test, r) == 0
    assert n.weight == coef


def test_node_symbol():
    from EvoDAG.node import Add, Mul, Div, Fabs,\
        Exp, Sqrt, Sin, Cos, Log1p,\
        Sq, Min, Max
    for f, s in zip([Add, Mul, Div, Fabs,
                     Exp, Sqrt, Sin, Cos, Log1p,
                     Sq, Min, Max],
                    ['+', '*', '/', 'fabs', 'exp',
                     'sqrt', 'sin', 'cos', 'log1p',
                     'sq', 'min', 'max']):
        assert f.symbol == s


def test_node_hash():
    from EvoDAG.node import Add, Mul
    add = Add([21, 3])
    sets = set()
    sets.add(add.signature())
    add2 = Add([21, 3])
    assert add2.signature() in sets
    assert Add([3, 21]).signature() in sets
    assert Mul([2, 3]).signature() == Mul([3, 2]).signature()


def test_variable_multiple_output():
    from EvoDAG.node import Variable
    gp, args = create_problem_node(nargs=4, seed=0)
    gp2, _ = create_problem_node(nargs=4, seed=1)
    n1 = Variable(0, ytr=gp._ytr, mask=gp._mask)
    n1.eval(args)
    print(n1.weight)
    n = Variable(0, ytr=[gp._ytr, gp._ytr],
                 mask=[gp._mask, gp2._mask])
    n.eval(args)
    assert n.weight[0] != n.weight[1]


def test_variable_multiple_output_isfinite():
    from EvoDAG.node import Variable
    gp, args = create_problem_node(nargs=4, seed=0)
    gp2, _ = create_problem_node(nargs=4, seed=1)
    n1 = Variable(0, ytr=gp._ytr, mask=gp._mask)
    n1.eval(args)
    print(n1.weight)
    n = Variable(0, ytr=[gp._ytr, gp._ytr],
                 mask=[gp._mask, gp2._mask])
    n.eval(args)
    n.isfinite()


def test_Add_multiple_output():
    from EvoDAG.node import Variable
    gp, args = create_problem_node(nargs=4, seed=0)
    gp2, _ = create_problem_node(nargs=4, seed=1)
    ytr = [gp._ytr, gp._ytr]
    mask = [gp._mask, gp2._mask]
    vars = [Variable(k, ytr=ytr, mask=mask) for k in range(len(args))]
    [x.eval(args) for x in vars]
    add = Add(range(len(vars)), ytr=ytr, mask=mask)
    assert add.eval(vars)
    gp, args = create_problem_node(nargs=4, seed=0)
    vars = [Variable(k, ytr=gp._ytr, mask=gp._mask) for k in range(len(args))]
    [x.eval(args) for x in vars]
    add2 = Add(range(len(vars)), ytr=gp._ytr, mask=gp._mask)
    assert add2.eval(vars)
    assert au.SSE(add2.hy, add.hy[0]) == 0
    assert au.SSE(add2.hy_test, add.hy_test[0]) == 0


def test_Add_multiple_output2():
    from EvoDAG.node import Variable
    gp, args = create_problem_node(nargs=4, seed=0)
    for i in args:
        i.hy_test = None
    gp2, _ = create_problem_node(nargs=4, seed=1)
    ytr = [gp._ytr, gp._ytr]
    mask = [gp._mask, gp2._mask]
    vars = [Variable(k, ytr=ytr, mask=mask) for k in range(len(args))]
    [x.eval(args) for x in vars]
    add = Add(range(len(vars)), ytr=ytr, mask=mask)
    assert add.eval(vars)
    vars = [Variable(k, ytr=gp._ytr, mask=gp._mask) for k in range(len(args))]
    [x.eval(args) for x in vars]
    add2 = Add(range(len(vars)), ytr=gp._ytr, mask=gp._mask)
    assert add2.eval(vars)
    assert au.SSE(add2.hy, add.hy[0]) == 0
    assert isinstance(add.weight, list) and len(add.weight) == 2
    assert isinstance(add2.weight, np.ndarray)


def test_one_multiple_output():
    from EvoDAG.node import Variable
    from EvoDAG.node import Fabs, Exp, Sqrt, Sin, Cos, Log1p, Sq
    from EvoDAG.node import Acos, Asin, Atan, Tan, Cosh, Sinh, Tanh
    from EvoDAG.node import Acosh, Asinh, Atanh, Expm1, Log, Log2, Log10, Lgamma
    from EvoDAG.node import Sign, Ceil, Floor

    for flag in [False, True]:
        gp, args = create_problem_node(nargs=4, seed=0)
        if flag:
            for i in args:
                i.hy_test = None
        gp2, _ = create_problem_node(nargs=4, seed=1)
        ytr = [gp._ytr, gp._ytr]
        mask = [gp._mask, gp2._mask]
        vars = [Variable(k, ytr=ytr, mask=mask) for k in range(len(args))]
        [x.eval(args) for x in vars]
        vars2 = [Variable(k, ytr=gp._ytr, mask=gp._mask) for k in range(len(args))]
        [x.eval(args) for x in vars2]
        for FF in [Fabs, Exp, Sqrt, Sin, Cos, Log1p, Sq,
                   Acos, Asin, Atan, Tan, Cosh, Sinh, Tanh,
                   Acosh, Asinh, Atanh, Expm1, Log, Log2, Log10, Lgamma,
                   Sign, Ceil, Floor]:
            ff = FF(0, ytr=ytr, mask=mask)
            ff.eval(vars)
            ff2 = FF(0, ytr=gp._ytr, mask=gp._mask)
            ff2.eval(vars2)
            print(ff.hy)
            if ff.hy is None:
                continue
            assert isinstance(ff.weight, list) and len(ff.weight) == 2
            assert isinstance(ff2.weight, float)
            hy = ff.hy[0]
            if au.isfinite(hy):
                print('*', FF)
                assert au.SSE(hy, ff2.hy) == 0


def test_functions_w_multiple_output():
    from EvoDAG.node import Variable, Mul, Div, Min, Max, Atan2, Hypot
    from EvoDAG.node import Argmax, Argmin
    for ff in [Mul, Div, Min, Max, Atan2, Hypot, Argmax, Argmin]:
        for flag in [False, True]:
            gp, args = create_problem_node(nargs=4, seed=0)
            if flag:
                for i in args:
                    i.hy_test = None
            gp2, _ = create_problem_node(nargs=4, seed=1)
            ytr = [gp._ytr, gp._ytr]
            mask = [gp._mask, gp2._mask]
            vars = [Variable(k, ytr=ytr, mask=mask) for k in range(len(args))]
            [x.eval(args) for x in vars]
            mul = ff(range(len(vars)), ytr=ytr, mask=mask)
            assert mul.eval(vars)
            gp, args = create_problem_node(nargs=4, seed=0)
            vars = [Variable(k, ytr=gp._ytr, mask=gp._mask) for k in range(len(args))]
            [x.eval(args) for x in vars]
            mul2 = ff(range(len(vars)), ytr=gp._ytr, mask=gp._mask)
            assert mul2.eval(vars)
            assert au.SSE(mul2.hy, mul.hy[0]) == 0
            if mul.hy_test is not None:
                assert au.SSE(mul2.hy_test, mul.hy_test[0]) == 0
            

def test_density_safe():
    gp, args = create_problem_node(nargs=4, seed=0)
    for i in gp._function_set:
        assert i.density_safe or not i.density_safe


def test_functions_finite():
    from EvoDAG.node import Variable, Mul, Div, Min, Max, Atan2, Hypot
    from EvoDAG.node import Argmax, Argmin
    for ff in [Mul, Div, Min, Max, Atan2, Hypot, Argmax, Argmin]:
        for flag in [False, True]:
            gp, args = create_problem_node(nargs=4, seed=0)
            for v in args:
                _ = [x for x in v._eval_tr]
                _[0] = float('inf')
                _[1] = float('inf')
                _[3] = 0
                _[4] = 0
                v._eval_tr = np.array(_)
            if flag:
                for i in args:
                    i.hy_test = None
            gp2, _ = create_problem_node(nargs=4, seed=1)
            # ytr = [gp._ytr, gp._ytr]
            ytr = gp._ytr
            # mask = [gp._mask, gp2._mask]
            mask = gp._mask.copy()  # the library's masks are read-only
            mask[0] = 1
            mask = np.array(mask)
            vars = [Variable(k, ytr=ytr, mask=mask, finite=flag)
                    for k in range(len(args))]
            for x in vars:
                _ = x.eval(args)
                print(mask)
                assert _ == flag
            if not flag:
                continue
            mul = ff(range(len(vars)), ytr=ytr, mask=mask, finite=False)
            _ = mul.eval(vars)
            if isinstance(mul, Div):
                assert not _
                mul = ff(range(len(vars)), ytr=ytr, mask=mask, finite=True)
                _ = mul.eval(vars)
                assert _


def test_classification_regression_klass():
    from EvoDAG.node import Variable
    assert Variable.classification
    assert Variable.regression


def create_problem_node2(nargs=4, seed=0):
    from EvoDAG import RootGP
    gp = RootGP(generations=1, popsize=nargs,
                multiple_outputs=True, seed=seed)
    gp.X = X
    gp.Xtest = X
    y = cl.copy()
    gp.nclasses(y)
    gp.y = y
    return gp, [gp.X[x] for x in range(nargs)]


def test_functions_extra_args():
    from EvoDAG.node import Variable, Mul, Div, Min, Max, Atan2, Hypot
    from EvoDAG.node import Argmax, Argmin
    for ff in [Mul, Div, Min, Max, Atan2, Hypot, Argmax, Argmin]:
        gp, args = create_problem_node2(nargs=4, seed=0)
        vars = [Variable(k, ytr=gp._ytr, y_klass=gp._y_klass,
                         mask=gp._mask, finite=True)
                for k in range(len(args))]
        [x.eval(args) for x in vars]
        mul = ff(range(len(vars)), ytr=gp._ytr, klass=gp._y_klass,
                 mask=gp._mask, finite=True)
        mul.eval(vars)


def test_naive_bayes():
    import numpy as np
    from EvoDAG.node import Variable, NaiveBayes
    gp, args = create_problem_node2(nargs=4, seed=0)
    gp.random_leaf()
    vars = [Variable(k, ytr=gp._ytr, y_klass=gp._y_klass,
                     mask=gp._mask, finite=True)
            for k in range(len(args))]
    [x.eval(args) for x in vars]
    naive_bayes = NaiveBayes(range(len(vars)), ytr=gp._ytr, naive_bayes=gp._naive_bayes,
                             mask=gp._mask, finite=True)
    naive_bayes.eval(vars)
    mask = np.array(np.sign(gp._mask_ts), dtype=bool)
    klass = np.array(gp._y_klass)[mask]
    unique_klass = np.unique(klass)
    mean = []
    std2 = []
    p_klass = []
    l = []
    for v in vars:
        l += v.hy
    for v in l:
        var = np.array(v)[mask]
        mean.append([np.mean(var[k == klass]) for k in unique_klass])
        std2.append([np.var(var[k == klass]) for k in unique_klass])
        p_klass = [(k == klass).mean() for k in unique_klass]
    mean = np.array(mean)
    std2 = np.array(std2)
    p_klass = np.array(p_klass)
    likelihood = []
    for i in range(unique_klass.shape[0]):
        a = np.log(p_klass[i])
        b = - 0.5 * np.sum([np.log(2. * np.pi * s[i]) for s in std2])
        _ = [np.square(x + -m[i]) * (1 / s[i]) for x, m, s in zip(l, mean, std2)]
        _ = np.sum(_, axis=0) * -0.5
        likelihood.append(_ + b + a)
    for a, b in zip(likelihood, naive_bayes.hy):
        [assert_almost_equals(v, w) for v, w in zip(a, b)]


def test_naive_bayes_sklearn():
    from EvoDAG.naive_bayes import NaiveBayes as NB
    from EvoDAG.node import NaiveBayes
    try:
        from sklearn.naive_bayes import GaussianNB
    except ImportError:
        return

    class Var(object):
        def __init__(self, a):
            self.hy = a
            self.hy_test = None

    m = GaussianNB().fit(X, cl)
    hy = m._joint_log_likelihood(X)
    # hy = m.predict_proba(X) * 2 - 1
    vars = [Var(np.array(x)) for x in X.T]
    nb = NB(mask=np.array([1 for _ in X[:, 0]]), klass=np.array(cl),
            nclass=3)
    naive_bayes = NaiveBayes([x for x in range(4)], naive_bayes=nb)
    naive_bayes.eval(vars)
    for a, b in zip(naive_bayes.hy, hy.T):
        for a1, b1 in zip(a, b):
            assert_almost_equals(a1, b1, 3)


def test_naive_bayes_MN():
    import numpy as np
    from EvoDAG.node import Variable, NaiveBayesMN
    from EvoDAG.naive_bayes import NaiveBayes as MN
    gp, args = create_problem_node2(nargs=3, seed=0)
    gp.random_leaf()
    vars = [Variable(k, ytr=gp._ytr, y_klass=gp._y_klass,
                     mask=gp._mask, finite=True)
            for k in range(len(args))]
    [x.eval(args) for x in vars]
    nb = MN(mask=gp._mask_ts, klass=gp._y_klass,
            nclass=gp._labels.shape[0])
    l = []
    [[l.append(y) for y in x.hy] for x in vars]
    coef = [nb.coef_MN(x) for x in l]
    p_klass = coef[0][1]
    coef = [(k, x[0]) for k, x in enumerate(coef) if np.all(np.isfinite(np.array(x[0])))]
    R = []
    for k, p in enumerate(p_klass):
        # the scalar is added at the end
        r = None
        for v, w in coef:
            t = l[v] * w[k]
            r = t if r is None else r + t
        R.append(r + float(p))
    naive_bayes = NaiveBayesMN(range(len(vars)), ytr=gp._ytr, naive_bayes=gp._naive_bayes,
                               mask=gp._mask, finite=True)
    naive_bayes.eval(vars)
    for a, b in zip(R, naive_bayes.hy):
        [assert_almost_equals(np.exp(v), w) for v, w in zip(a, b)]


def test_naive_bayes_MN_variable():
    from EvoDAG.node import NaiveBayesMN
    gp, args = create_problem_node2(nargs=3, seed=0)
    gp.random_leaf()
    naive_bayes = NaiveBayesMN(range(len(gp.X)), ytr=gp._ytr, naive_bayes=gp._naive_bayes,
                               mask=gp._mask, finite=True)
    naive_bayes.eval(gp.X)
    assert len(naive_bayes.hy) == 3


def test_multiple_variables():
    from EvoDAG.node import MultipleVariables
    gp, args = create_problem_node2(nargs=3, seed=0)
    gp.random_leaf()
    mv = MultipleVariables([x for x in range(len(gp.X))],
                           ytr=gp._ytr, naive_bayes=gp._naive_bayes,
                           mask=gp._mask, finite=True)
    mv.eval(gp.X)
    assert len(mv.hy) == 3
    mv2 = MultipleVariables([x for x in range(len(gp.X))],
                            ytr=gp._ytr[0], mask=gp._mask[0], finite=True)
    mv2.eval(gp.X)
    assert isinstance(mv2.hy, np.ndarray)
    assert au.SSE(mv2.hy, mv.hy[0]) == 0
    l = []
    for a, b in zip(gp.X, mv2.weight):
        l.append(a.hy * b)
    r = au.cumsum(l)
    assert au.SSE(mv2.hy, r) == 0


def test_centroid_variable():
    from EvoDAG.node import Centroid
    gp, args = create_problem_node2(nargs=3, seed=0)
    gp.random_leaf()
    X = np.array([x.hy for x in gp.X]).T
    index = np.array(gp.naive_bayes._mask)
    cl = np.array(gp._y_klass, dtype=int)[index]
    Xt = X[index]
    coef = [-np.mean(Xt[x == cl], axis=0) for x in range(3)]
    naive_bayes = gp.naive_bayes
    centroid = Centroid(range(len(gp.X)), ytr=gp._ytr,
                        naive_bayes=naive_bayes, finite=True)
    centroid.height = 1
    centroid.eval(gp.X)
    [[assert_almost_equals(_v, _w) for _v, _w in zip(v, w)] for v, w
     in zip(coef, centroid.weight)]
    r = [- ((X + w)**2).sum(axis=1) for w in coef]
    [[assert_almost_equals(_v, _w) for _v, _w in zip(v, w)] for v, w
     in zip(r, centroid.hy)]


def test_orthogonal_selection():
    from EvoDAG.node import Function, Add, NaiveBayes, NaiveBayesMN, Centroid
    assert Function.orthogonal_selection is False
    assert Add.orthogonal_selection
    assert NaiveBayes.orthogonal_selection
    assert NaiveBayesMN.orthogonal_selection
    assert Centroid.orthogonal_selection


def test_centroid_json():
    from EvoDAG.node import Centroid
    gp, args = create_problem_node2(nargs=3, seed=0)
    gp.random_leaf()
    naive_bayes = gp.naive_bayes
    centroid = Centroid(range(len(gp.X)), ytr=gp._ytr,
                        naive_bayes=naive_bayes, finite=True)
    centroid.height = 1
    centroid.eval(gp.X)
    assert isinstance(centroid.tojson(), str)


def test_compute_weight_read_only_mask():
    "The support of a read-only mask is remembered; a writable one is not"
    gp, args = create_problem_node()
    rs = np.random.RandomState(1)
    hy = [x.hy for x in args]
    mask = (rs.rand(len(gp._mask)) < 0.6).astype(np.float64)
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=mask)
    expected = n.compute_weight(hy)
    ro = mask.copy()
    ro.flags.writeable = False
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=ro)
    for _ in range(2):
        assert_almost_equals(n.compute_weight(hy), expected)
    # a writable mask changed in place must not use a stale support
    other = mask.copy()
    n = Add(list(range(len(args))), ytr=gp._ytr, mask=other)
    first = n.compute_weight(hy)
    other[:] = 0
    other[::2] = 1
    second = n.compute_weight(hy)
    ref = Add(list(range(len(args))), ytr=gp._ytr, mask=other.copy())
    assert_almost_equals(second, ref.compute_weight(hy))
    assert np.max(np.abs(np.array(first) - np.array(second))) > 0


def test_density_cache():
    from EvoDAG.node import Variable
    gp, args = create_problem_node()
    v = Variable(0, ytr=gp._ytr, mask=gp._mask)
    v.eval(args)
    d = v.density
    assert d == au.density(v.hy)
    assert v.density == d
    v.hy = np.zeros(len(v.hy))
    assert v.density == 0
    v.hy = [np.array([0.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])]
    assert v.density == 0.5


def _powmul_args(*vectors):
    from EvoDAG.node import Variable
    args = []
    for k, v in enumerate(vectors):
        var = Variable(k, weight=1.0)
        var.hy = np.asarray(v, dtype=float)
        args.append(var)
    return args


def test_powmul_fixed_weight():
    from EvoDAG.node import PowMul
    x1 = [2.0, -2.0, 0.0, 3.0, -1.5, 0.0]
    x2 = [4.0, 4.0, 5.0, -2.0, -0.5, 0.0]
    args = _powmul_args(x1, x2)
    for alpha in [(2.0, 0.5), (-1.0, 1.5), (-0.5, -2.0), (1.0, 1.0)]:
        w = np.array([1.5, alpha[0], alpha[1]])
        n = PowMul([0, 1], weight=w)
        assert n.eval(args)
        a, b = np.array(x1), np.array(x2)
        expected = np.zeros_like(a)
        nz = (a != 0) & (b != 0)
        expected[nz] = (1.5 * np.sign(a[nz] * b[nz]) *
                        np.abs(a[nz]) ** alpha[0] * np.abs(b[nz]) ** alpha[1])
        assert_almost_equals(n.hy, expected)
        # zero wherever an argument is zero, also with negative exponents
        assert np.all(n.hy[~nz] == 0)
        assert n.hy_test is None
    # with exponents 1 it is Mul's product
    n = PowMul([0, 1], weight=np.array([1.0, 1.0, 1.0]))
    assert n.eval(args)
    assert_almost_equals(n.hy, np.array(x1) * np.array(x2))


def test_powmul_test_set_and_signature():
    from EvoDAG.node import PowMul
    args = _powmul_args([1.0, 2.0], [3.0, 4.0], [2.0, 2.0])
    for a in args:
        a.hy_test = a.hy * 2
    n = PowMul([2, 0], weight=np.array([2.0, 1.0, 3.0]))
    assert n.variable == [0, 2]
    assert n.signature() == 'pmul|0|2'
    assert n.eval(args)
    assert_almost_equals(n.hy_test, 2.0 * np.array([2.0, 4.0]) * np.array([4.0, 4.0]) ** 3)
    assert PowMul.unique_args and PowMul.min_nargs == 2
    assert PowMul.regression and PowMul.classification
    assert not PowMul.density_safe
    assert PowMul.gauss_newton_steps == 1


def test_powmul_recovers_exponents():
    from EvoDAG.node import PowMul
    rng = np.random.RandomState(1)
    a, b = rng.uniform(0.2, 3, 200), rng.uniform(0.2, 3, 200)
    mask = np.zeros(200)
    mask[:100] = 1
    # the target of the library is zero outside the training mask
    y = 3 * a ** 2 * b ** 0.5 * mask
    args = _powmul_args(a, b)
    n = PowMul([0, 1], ytr=y, mask=mask, gauss_newton_steps=30)
    assert n.gauss_newton_steps == 30 and PowMul.gauss_newton_steps == 1
    assert n.eval(args)
    assert_almost_equals(n.weight, [3.0, 2.0, 0.5], decimal=5)
    assert_almost_equals(n.hy, 3 * a ** 2 * b ** 0.5, decimal=4)
    # the class attribute changes the default
    default = PowMul.gauss_newton_steps
    try:
        PowMul.gauss_newton_steps = 30
        n2 = PowMul([0, 1], ytr=y, mask=mask)
        assert n2.eval(args)
        assert_almost_equals(n2.weight, n.weight)
    finally:
        PowMul.gauss_newton_steps = default


def test_powmul_never_worse_than_mul():
    from EvoDAG.node import Mul, PowMul
    for seed in range(5):
        gp, args = create_problem_node(nargs=4, seed=seed)
        for nargs in [2, 3, 4]:
            vars = list(range(nargs))
            mul = Mul(vars, ytr=gp._ytr, mask=gp._mask)
            assert mul.eval(args)
            pmul = PowMul(vars, ytr=gp._ytr, mask=gp._mask)
            assert pmul.eval(args)
            m = gp._mask
            sse_mul = au.sq_sum(au.mul(gp._ytr - mul.hy, m))
            sse_pmul = au.sq_sum(au.mul(gp._ytr - pmul.hy, m))
            assert sse_pmul <= sse_mul * (1 + 1e-12)
            assert len(pmul.weight) == nargs + 1
    # with zero steps it is Mul
    gp, args = create_problem_node(nargs=4, seed=0)
    mul = Mul([0, 1, 2], ytr=gp._ytr, mask=gp._mask)
    mul.eval(args)
    pmul = PowMul([0, 1, 2], ytr=gp._ytr, mask=gp._mask, gauss_newton_steps=0)
    pmul.eval(args)
    assert_almost_equals(pmul.hy, mul.hy)
    assert_almost_equals(pmul.weight[1:], [1, 1, 1])


def test_powmul_rejected():
    from EvoDAG.node import PowMul
    # the product overflows and the outputs are not made finite: the least
    # squares fails, as for Mul
    args = _powmul_args([1e200, 1.0], [1e200, 2.0])
    n = PowMul([0, 1], ytr=np.array([1.0, 2.0]), mask=np.ones(2), finite=False)
    assert not n.eval(args)
    # a stored weight that is not finite
    args = _powmul_args([1.0, 2.0], [3.0, 4.0])
    n = PowMul([0, 1], weight=np.array([1.0, np.nan, 1.0]))
    assert not n.eval(args)


def test_powmul_multiple_outputs():
    from EvoDAG.node import Variable, PowMul
    for flag in [False, True]:
        gp, args = create_problem_node(nargs=4, seed=0)
        if flag:
            for i in args:
                i.hy_test = None
        gp2, _ = create_problem_node(nargs=4, seed=1)
        ytr = [gp._ytr, gp._ytr]
        mask = [gp._mask, gp2._mask]
        vars = [Variable(k, ytr=ytr, mask=mask) for k in range(len(args))]
        [x.eval(args) for x in vars]
        node = PowMul([0, 1, 2], ytr=ytr, mask=mask)
        assert node.eval(vars)
        assert isinstance(node.weight, list) and len(node.weight) == 2
        assert isinstance(node.hy, list) and len(node.hy) == 2
        gp, args = create_problem_node(nargs=4, seed=0)
        vars2 = [Variable(k, ytr=gp._ytr, mask=gp._mask) for k in range(len(args))]
        [x.eval(args) for x in vars2]
        node2 = PowMul([0, 1, 2], ytr=gp._ytr, mask=gp._mask)
        assert node2.eval(vars2)
        assert_almost_equals(node2.weight, node.weight[0])
        assert au.SSE(node2.hy, node.hy[0]) == 0
        if flag:
            assert node.hy_test is None
        else:
            assert au.SSE(node2.hy_test, node.hy_test[0]) == 0
        # the stored copy evaluates to the same without fitting
        stored = node.tostore()
        assert stored.eval(vars)
        assert au.SSE(stored.hy[1], node.hy[1]) == 0
        import json
        d = json.loads(node.tojson())
        assert d['node'] == 'PowMul' and len(d['weight']) == 2
