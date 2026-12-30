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


import numpy as np
from .linalg_solve import compute_weight
from .cython_utils import naive_bayes as NB
from .cython_utils import _naive_bayes_MN_stored as MN
from .cython_utils import naive_bayes_isfinite, naive_bayes_isfinite_MN
from .cython_utils import centroid_coef
from . import array_utils as au


def _unary(symbol):
    return getattr(au, symbol)


class Variable(object):
    """Terminal node: a variable of the input (or a stored node) times a least-squares weight; arity 0."""
    classification = True
    regression = True

    def __init__(self, variable, weight=None, ytr=None,
                 mask=None, height=0, finite=True, **kwargs):
        if isinstance(variable, list):
            variable = variable if len(variable) > 1 else variable[0]
        self._variable = variable
        self._weight = weight
        self._eval_tr = None
        self._eval_ts = None
        self._ytr = ytr
        self._mask = mask
        self._fitness = None
        self._fitness_vs = None
        self._position = 0
        self._height = height
        self._multiple_outputs = False
        self._n_outputs = 1
        self._finite = finite
        if isinstance(ytr, list) and len(ytr) > 1:
            self._multiple_outputs = True
            self._n_outputs = len(ytr)

    @property
    def height(self):
        """Height of the node in the DAG; zero for the nodes created directly from the inputs."""
        return self._height

    @height.setter
    def height(self, v):
        self._height = v

    def tostore(self):
        """Return a light copy that keeps the variable, weight, position, height and fitness but not the outputs."""
        ins = self.__class__(self.variable, weight=self.weight)
        ins.position = self.position
        ins.height = self.height
        ins._fitness = self._fitness
        ins._fitness_vs = self._fitness_vs
        ins._multiple_outputs = self._multiple_outputs
        ins._n_outputs = self._n_outputs
        return ins

    def w2dict(self):
        """Return the weight with each entry converted to plain Python lists, ready to be serialized."""
        return [x.tolist() for x in self.weight]

    def _tojson(self):
        return dict(node=self.__class__.__name__,
                    variable=self.variable,
                    weight=self.w2dict(),
                    position=self.position, height=self.height, fitness=self._fitness,
                    fitness_vs=self._fitness_vs, multiple_outputs=self._multiple_outputs,
                    n_outputs=self._n_outputs)

    def tojson(self):
        """Return a JSON string with the node class, variable, weight, position, height and fitness."""
        import json
        _ = self._tojson()
        return json.dumps(_)

    @property
    def position(self):
        "Position where this variable is in the history"
        return self._position

    @position.setter
    def position(self, v):
        self._position = v

    @property
    def fitness(self):
        "Stores the fitness on the training set"
        return self._fitness

    @fitness.setter
    def fitness(self, v):
        self._fitness = v

    @property
    def fitness_vs(self):
        "Stores the fitness on the validation set"
        return self._fitness_vs

    @fitness_vs.setter
    def fitness_vs(self, v):
        self._fitness_vs = v

    @property
    def variable(self):
        "The variable is indicated by the position in EvoDAG.X"
        return self._variable

    @variable.setter
    def variable(self, v):
        self._variable = v

    @property
    def weight(self):
        "The weight is obtained by OLS on RootGP._ytr"
        return self._weight

    @weight.setter
    def weight(self, v):
        self._weight = v

    def compute_weight(self, r, ytr=None, mask=None):
        """Returns the weight (w) using OLS of r * w = gp._ytr """
        ytr = self._ytr if ytr is None else ytr
        mask = self._mask if mask is None else mask
        return compute_weight(r, ytr, mask)

    def raw_outputs(self, X):
        """Return the outputs of the referenced variable on the training and test sets, before the weight."""
        r = X[self.variable].hy
        hr = X[self.variable].hy_test
        return r, hr

    def set_weight(self, r):
        """Compute the weight by least squares on the training set if not set; False if it cannot be computed."""
        if self.weight is None:
            if not self._multiple_outputs:
                ytr = [self._ytr]
                mask = [self._mask]
            else:
                ytr = self._ytr
                mask = self._mask
            W = []
            for _ytr, _mask in zip(ytr, mask):
                w = self.compute_weight([r], ytr=_ytr, mask=_mask)
                if w is None:
                    return False
                W.append(w[0])
            if not self._multiple_outputs:
                self.weight = W[0]
            else:
                self.weight = W
        return True

    def _mul(self, a, w):
        if isinstance(w, np.ndarray) and w.size == 1:
            # a size-1 array (ndim > 0) is not a scalar for au.mul_scalar
            w = w.item()
        if not isinstance(w, list):
            return au.mul_scalar(a, w)
        if not isinstance(a, list):
            return [au.mul_scalar(a, x) for x in w]
        return [au.mul_scalar(x, y) for x, y in zip(a, w)]

    def eval(self, X):
        """Evaluate the node on X, setting hy and hy_test to the weighted outputs; False if no weight is found."""
        r, hr = self.raw_outputs(X)
        if isinstance(r, list):
            if self._finite:
                r = [au.finite(x) for x in r]
            else:
                r = [x for x in r]
        else:
            if self._finite:
                r = au.finite(r)
        if not self.set_weight(r):
            return False
        self.hy = self._mul(r, self.weight)
        if hr is not None:
            if isinstance(hr, list):
                if self._finite:
                    hr = [au.finite(x) for x in hr]
                else:
                    hr = [x for x in hr]
            else:
                if self._finite:
                    hr = au.finite(hr)
            self.hy_test = self._mul(hr, self.weight)
        return True

    def isfinite(self):
        "Test whether the predicted values are finite"
        if self._multiple_outputs:
            if self.hy_test is not None:
                r = [(au.isfinite(hy) and (hyt is None or au.isfinite(hyt)))
                     for hy, hyt in zip(self.hy, self.hy_test)]
            else:
                r = [au.isfinite(hy) for hy in self.hy]
            return np.all(r)
        return au.isfinite(self.hy) and (self.hy_test is None or
                                         au.isfinite(self.hy_test))

    def normalize(self):
        """Do nothing; the subclasses that need to rescale their outputs override it."""
        pass

    @property
    def hy(self):
        "Predicted values of the training and validation set"
        return self._eval_tr

    @hy.setter
    def hy(self, v):
        self._eval_tr = v
        if self._labels_cache is not None:
            self._labels_cache = None

    # predicted labels of the node (see ``labels``); it is only set on the
    # individuals of the population and is dropped when ``hy`` is replaced
    _labels_cache = None

    def labels(self, classifier=True):
        """Labels predicted by the node on the training examples, remembered
        until ``hy`` is replaced or released: ``argmax`` of the outputs in
        classification and ``sign + 1`` of the output in regression. They are
        what the agreement heuristic compares, thousands of times per fit."""
        labels = self._labels_cache
        if labels is None:
            if classifier:
                labels = au.argmax(self.hy)
            else:
                labels = au.sign(self.hy) + 1.0
            self._labels_cache = labels
        return labels

    # set by the nodes whose output stores entries that are zero (see
    # cython_utils._naive_bayes_MN_stored)
    _stored_density = None
    _density_cache = None

    @property
    def density(self):
        """Fraction of the entries of the predicted values that are not zero
        (average over the outputs); it drives the choice of functions"""
        if self._stored_density is not None:
            return sum(self._stored_density) / len(self._stored_density)
        hy = self.hy
        cache = self._density_cache
        if cache is not None and cache[0] is hy:
            return cache[1]
        if isinstance(hy, list):
            density = sum([au.density(x) for x in hy]) / len(hy)
        else:
            density = au.density(hy)
        # the population asks twice (when the node enters and when it leaves)
        self._density_cache = (hy, density)
        return density

    @property
    def hy_test(self):
        "Predicted values of the test set"
        return self._eval_ts

    @hy_test.setter
    def hy_test(self, v):
        self._eval_ts = v


class Function(Variable):
    """Base class of the nodes that combine other nodes; two arguments by default."""
    nargs = 2
    unique_args = False
    orthogonal_selection = False

    def tostore(self):
        """Return a light copy of the node as in Variable, which also stores the number of arguments."""
        ins = super(Function, self).tostore()
        ins.nargs = self.nargs
        return ins

    def _tojson(self):
        ins = super(Function, self)._tojson()
        ins['nargs'] = self.nargs
        return ins

    def signature(self):
        """Return a string made of the symbol and the argument positions, used to detect repeated nodes."""
        vars = self._variable
        if not isinstance(vars, list):
            vars = [vars]
        c = self.symbol + '|' + '|'.join([str(x) for x in vars])
        return c

    def hy2listM(self, X):
        """Return the training and test outputs of the argument nodes X as lists, one list per output if multiple."""
        if not self._multiple_outputs:
            hy = [x.hy for x in X]
            if X[0].hy_test is not None:
                hyt = [x.hy_test for x in X]
            else:
                hyt = None
        else:
            hy = [list() for x in range(self._n_outputs)]
            [[hy[k].append(x.hy[k]) for x in X] for k in range(self._n_outputs)]
            if X[0].hy_test is not None:
                hyt = [list() for x in range(self._n_outputs)]
                [[hyt[k].append(x.hy_test[k]) for x in X]
                 for k in range(self._n_outputs)]
            else:
                hyt = None
        return hy, hyt

    def hy2list(self, X):
        """Return the training and test outputs of the single argument node X as lists of vectors."""
        if not self._multiple_outputs:
            hy = [X.hy]
            hyt = [X.hy_test]
        else:
            hy = X.hy
            hyt = X.hy_test
        return hy, hyt

    def return_r_hr(self, r, hr):
        """Unwrap r and hr when they hold a single vector and turn an empty hr into None."""
        if len(r) == 1:
            r = r[0]
        if hr is None:
            pass
        elif len(hr) == 0:
            hr = None
        elif len(hr) == 1:
            hr = hr[0]
        return r, hr


class Function1(Function):
    """Base class of the nodes that apply a function to their arguments and fit one weight per output."""
    def set_weight(self, r):
        """Compute one least-squares weight per output from the function result r if not set; False on failure."""
        if self.weight is None:
            if not self._multiple_outputs:
                ytr = [self._ytr]
                mask = [self._mask]
                r = [r]
            else:
                ytr = self._ytr
                mask = self._mask
            W = []
            for _r, _ytr, _mask in zip(r, ytr, mask):
                w = self.compute_weight([_r], ytr=_ytr, mask=_mask)
                if w is None:
                    return False
                W.append(w[0])
            if not self._multiple_outputs:
                self.weight = W[0]
            else:
                self.weight = W
        return True

    def _raw_outputs(self, X, func):
        X = X[self.variable]
        hy, hyt = self.hy2list(X)
        func = _unary(func)
        r = [func(x) for x in hy]
        hr = None
        if hyt is not None:
            hr = [func(x) for x in hyt if x is not None]
        return self.return_r_hr(r, hr)

    def raw_outputs(self, X):
        """Apply the function named by the symbol to the training and test outputs of the argument."""
        return self._raw_outputs(X, self.symbol)


class Add(Function):
    """Sum of its arguments, each times a least-squares coefficient; arity 5 by default (at least 2); symbol +."""
    nargs = 5
    symbol = '+'
    unique_args = True
    min_nargs = 2
    density_safe = True
    orthogonal_selection = True

    def __init__(self, *args, **kwargs):
        super(Add, self).__init__(*args, **kwargs)
        self._variable = sorted(self._variable)

    @staticmethod
    def cumsum(r):
        """Element-wise sum of a list of vectors."""
        return au.cumsum(r)

    def set_weight(self, hy):
        """Compute the least-squares coefficients of the arguments hy on the training set; False on failure."""
        if self.weight is not None:
            return True
        if not self._multiple_outputs:
            w = self.compute_weight(hy, ytr=self._ytr, mask=self._mask)
            if w is None:
                return False
            self.weight = w
        else:
            W = []
            for _hy, _ytr, _mask in zip(hy, self._ytr, self._mask):
                w = self.compute_weight(_hy, ytr=_ytr, mask=_mask)
                if w is None:
                    return False
                W.append(w)
            self.weight = W
        return True

    @staticmethod
    def _mul(a, b):
        return [_a * _b for _a, _b in zip(a, b)]

    def eval(self, X):
        """Evaluate the node on X as the weighted sum of its arguments on the training and test sets."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        if not self.set_weight(hy):
            return False
        if self._multiple_outputs:
            r = [self.cumsum(self._mul(a, w)) for a, w in zip(hy, self.weight)]
            if hyt is not None:
                hr = [self.cumsum(self._mul(a, w)) for a, w in zip(hyt, self.weight)]
            else:
                hr = None
        else:
            r = self.cumsum([au.mul_scalar(x, w) for x, w in zip(hy, self.weight)])
            if hyt is not None:
                hr = self.cumsum([au.mul_scalar(x, w) for x, w in zip(hyt, self.weight)])
            else:
                hr = None
        self.hy = r
        self.hy_test = hr
        return True


class Mul(Function1):
    """Element-wise product of its arguments (two by default), scaled by a least-squares weight; symbol ``*``."""
    symbol = '*'
    density_safe = False

    def __init__(self, *args, **kwargs):
        super(Mul, self).__init__(*args, **kwargs)
        self._variable = sorted(self._variable)

    @staticmethod
    def cumprod(r):
        """Element-wise product of a list of vectors."""
        return au.cummul(r)

    def raw_outputs(self, X):
        """Return the element-wise product of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [self.cumprod(x) for x in hy]
            if hyt is not None:
                hr = [self.cumprod(x) for x in hyt]
        else:
            r = self.cumprod(hy)
            if hyt is not None:
                hr = self.cumprod(hyt)
        return r, hr


class PowMul(Function1):
    """Power product of its arguments with one fitted exponent per argument; symbol ``pmul``.

    The output, per output of the node, is

    .. math:: w \\cdot \\mathrm{sign}\\left(\\prod_i x_i\\right) \\prod_i |x_i|^{\\alpha_i},

    which is zero wherever an argument is zero, also with negative exponents
    (as in ``array_utils.mul``, zero times infinity is zero). With every
    :math:`\\alpha_i = 1` it is :class:`Mul`. Per-argument scale factors
    would collapse into the single weight :math:`w`; the exponents do not.

    The exponents are fitted on the training part, against the target, by
    Gauss-Newton in the original space starting at :math:`\\alpha = 1`: a step
    solves by least squares :math:`y \\approx c_0 g + \\sum_i c_i\\, g \\log|x_i|`,
    where :math:`g` is the product with the current exponents, and sets
    :math:`\\alpha_i \\leftarrow \\alpha_i + c_i / c_0`. A step is kept only if
    the training sum of squared errors of the refitted weight decreases,
    so the node is never worse than :class:`Mul` on the training part. The
    number of steps is ``gauss_newton_steps`` (a class attribute, 1 by
    default, also accepted as a constructor keyword); after the steps
    :math:`w` is the least-squares weight of :math:`g`, as in
    :class:`Function1`.

    It is opt-in: it is not in the engine's default ``function_set`` nor in
    the parameter files, and the parameter key ``PowMul`` (its arity, or a
    boolean) switches it on. The weight of each output is the array
    ``[w, alpha_1, ..., alpha_n]`` (a list of them with several outputs).

    Examples
    --------
    With a given weight the node evaluates without fitting:

    >>> import numpy as np
    >>> from EvoDAG.node import Variable, PowMul
    >>> x1 = Variable(0, weight=1.0)
    >>> x1.hy = np.array([4.0, -1.0, 0.0])
    >>> x2 = Variable(1, weight=1.0)
    >>> x2.hy = np.array([9.0, 4.0, 2.0])
    >>> node = PowMul([0, 1], weight=np.array([3.0, 2.0, 0.5]))
    >>> node.eval([x1, x2])
    True
    >>> np.round(node.hy, 10).tolist()
    [144.0, -6.0, 0.0]

    The exponents are fitted against the target:

    >>> rng = np.random.RandomState(0)
    >>> a, b = rng.uniform(0.5, 2, 100), rng.uniform(0.5, 2, 100)
    >>> X = [Variable(0, weight=1.0), Variable(1, weight=1.0)]
    >>> X[0].hy, X[1].hy = a, b
    >>> node = PowMul([0, 1], ytr=3 * a ** 2 * np.sqrt(b), mask=np.ones(100),
    ...               gauss_newton_steps=20)
    >>> node.eval(X)
    True
    >>> np.round(node.weight, 4).tolist()
    [3.0, 2.0, 0.5]
    """
    symbol = 'pmul'
    nargs = 2
    min_nargs = 2
    unique_args = True
    density_safe = False
    regression = True
    gauss_newton_steps = 1

    def __init__(self, *args, gauss_newton_steps=None, **kwargs):
        super(PowMul, self).__init__(*args, **kwargs)
        self._variable = sorted(self._variable)
        if gauss_newton_steps is not None:
            self.gauss_newton_steps = gauss_newton_steps

    @staticmethod
    def power(xs, alpha):
        """``sign(prod x) * prod |x_i| ** alpha_i`` of the vectors ``xs``; zero wherever an argument is zero."""
        sgn = au.sign(au.cummul(xs))
        logs = [au.log(au.fabs(x)) for x in xs]
        return PowMul._power(sgn, logs, alpha)

    @staticmethod
    def _power(sgn, logs, alpha):
        # where an argument is zero its log is -inf and the sum may be nan;
        # the sign is zero there and au.mul gives zero
        with np.errstate(invalid='ignore', over='ignore'):
            s = [au.mul_scalar(lg, float(a)) for lg, a in zip(logs, alpha)]
            return au.mul(sgn, au.exp(au.cumsum(s)))

    def _finite_output(self, g):
        if self._finite:
            g = au.finite(g)
        return g

    @staticmethod
    def _sse(g, w, ytr, mask):
        r = ytr - au.mul_scalar(g, w)
        return au.sq_sum(au.mul(r, mask))

    def _fit_output(self, xs, ytr, mask):
        """Return ``[w, alpha_1, ..., alpha_n]`` fitted for one output, or None if the first least squares fails."""
        if not isinstance(mask, np.ndarray):
            mask = np.full(ytr.shape[0], float(mask))
        sgn = au.sign(au.cummul(xs))
        logs = [au.log(au.fabs(x)) for x in xs]
        alpha = np.ones(len(xs))
        g = self._finite_output(self._power(sgn, logs, alpha))
        w = self.compute_weight([g], ytr=ytr, mask=mask)
        if w is None:
            return None
        w = w[0]
        sse = self._sse(g, w, ytr, mask)
        for _ in range(self.gauss_newton_steps):
            cols = [g] + [au.mul(g, lg) for lg in logs]
            if not all([au.isfinite(c) for c in cols]):
                break
            c = self.compute_weight(cols, ytr=ytr, mask=mask)
            if c is None or c[0] == 0:
                break
            _alpha = alpha + np.asarray(c[1:]) / c[0]
            if not np.all(np.isfinite(_alpha)):
                break
            _g = self._finite_output(self._power(sgn, logs, _alpha))
            if not au.isfinite(_g):
                break
            _w = self.compute_weight([_g], ytr=ytr, mask=mask)
            if _w is None:
                break
            _w = _w[0]
            _sse = self._sse(_g, _w, ytr, mask)
            if not _sse < sse:
                break
            alpha, g, w, sse = _alpha, _g, _w, _sse
        return np.concatenate([[w], alpha])

    def set_weight(self, hy):
        """Fit ``[w, alpha_1, ..., alpha_n]`` per output from the argument outputs hy if not set; False on failure."""
        if self.weight is not None:
            return True
        if not self._multiple_outputs:
            w = self._fit_output(hy, self._ytr, self._mask)
            if w is None:
                return False
            self.weight = w
            return True
        W = []
        for _hy, _ytr, _mask in zip(hy, self._ytr, self._mask):
            w = self._fit_output(_hy, _ytr, _mask)
            if w is None:
                return False
            W.append(w)
        self.weight = W
        return True

    def _output(self, xs, w):
        return au.mul_scalar(self._finite_output(self.power(xs, w[1:])), float(w[0]))

    def eval(self, X):
        """Evaluate the node on X, fitting the weight and the exponents if they are not set."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        if not self.set_weight(hy):
            return False
        weight = self.weight
        if self._multiple_outputs:
            if not all([np.all(np.isfinite(w)) for w in weight]):
                return False
            self.hy = [self._output(x, w) for x, w in zip(hy, weight)]
            if hyt is not None:
                self.hy_test = [self._output(x, w) for x, w in zip(hyt, weight)]
        else:
            if not np.all(np.isfinite(weight)):
                return False
            self.hy = self._output(hy, weight)
            if hyt is not None:
                self.hy_test = self._output(hyt, weight)
        return True


class Div(Function1):
    """Element-wise division of the first argument by the second, scaled by a least-squares weight; symbol /."""
    symbol = '/'
    density_safe = False

    def raw_outputs(self, X):
        """Return the element-wise division of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [au.div(x[0], x[1]) for x in hy]
            if hyt is not None:
                hr = [au.div(x[0], x[1]) for x in hyt]
        else:
            r = au.div(hy[0], hy[1])
            if hyt is not None:
                hr = au.div(hyt[0], hyt[1])
        return r, hr


class Atan2(Function1):
    """Element-wise two-argument arctangent of its two arguments, scaled by a least-squares weight; symbol atan2."""
    symbol = 'atan2'
    density_safe = False

    def raw_outputs(self, X):
        """Return the two-argument arctangent of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [au.atan2(x[0], x[1]) for x in hy]
            if hyt is not None:
                hr = [au.atan2(x[0], x[1]) for x in hyt]
        else:
            r = au.atan2(hy[0], hy[1])
            if hyt is not None:
                hr = au.atan2(hyt[0], hyt[1])
        return r, hr


class Hypot(Function1):
    """Element-wise square root of the sum of the squares of its two arguments, scaled by a least-squares weight."""
    symbol = 'hypot'
    density_safe = True

    def raw_outputs(self, X):
        """Return the hypotenuse of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [au.hypot(x[0], x[1]) for x in hy]
            if hyt is not None:
                hr = [au.hypot(x[0], x[1]) for x in hyt]
        else:
            r = au.hypot(hy[0], hy[1])
            if hyt is not None:
                hr = au.hypot(hyt[0], hyt[1])
        return r, hr


class OneArg(Function1):
    """Base class of the nodes with a single argument that apply a function element-wise and scale it by a weight."""
    nargs = 1


class Acos(OneArg):
    """Element-wise arccosine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'acos'
    density_safe = False


class Asin(OneArg):
    """Element-wise arcsine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'asin'
    density_safe = True


class Atan(OneArg):
    """Element-wise arctangent of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'atan'
    density_safe = True


class Cos(OneArg):
    """Element-wise cosine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'cos'
    density_safe = False


class Sin(OneArg):
    """Element-wise sine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'sin'
    density_safe = True


class Tan(OneArg):
    """Element-wise tangent of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'tan'
    density_safe = True


class Cosh(OneArg):
    """Element-wise hyperbolic cosine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'cosh'
    density_safe = False


class Sinh(OneArg):
    """Element-wise hyperbolic sine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'sinh'
    density_safe = True


class Tanh(OneArg):
    """Element-wise hyperbolic tangent of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'tanh'
    density_safe = True


class Acosh(OneArg):
    """Element-wise inverse hyperbolic cosine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'acosh'
    density_safe = False


class Asinh(OneArg):
    """Element-wise inverse hyperbolic sine of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'asinh'
    density_safe = True


class Atanh(OneArg):
    """Element-wise inverse hyperbolic tangent of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'atanh'
    density_safe = True


class Exp(OneArg):
    """Element-wise exponential of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'exp'
    density_safe = False


class Expm1(OneArg):
    """Element-wise exponential minus one of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'expm1'
    density_safe = True


class Log(OneArg):
    """Element-wise natural logarithm of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'log'
    density_safe = False


class Log2(OneArg):
    """Element-wise base 2 logarithm of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'log2'
    density_safe = False


class Log10(OneArg):
    """Element-wise base 10 logarithm of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'log10'
    density_safe = False


class Log1p(OneArg):
    """Element-wise natural logarithm of one plus the value of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'log1p'
    density_safe = True


class Lgamma(OneArg):
    """Element-wise logarithm of the absolute value of the gamma function of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'lgamma'
    density_safe = False


class Sqrt(OneArg):
    """Element-wise square root of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'sqrt'
    density_safe = True


class Sq(OneArg):
    """Element-wise square of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'sq'
    density_safe = True


class Sign(OneArg):
    """Element-wise sign (-1, 0 or 1) of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'sign'
    density_safe = True


class Fabs(OneArg):
    """Element-wise absolute value of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'fabs'
    density_safe = True


class Ceil(OneArg):
    """Element-wise ceiling of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'ceil'
    density_safe = True


class Floor(OneArg):
    """Element-wise floor of its single argument, scaled by a least-squares weight; arity 1."""
    symbol = 'floor'
    density_safe = True


class Min(Function1):
    """Element-wise minimum of its arguments (two by default, at least 2), scaled by a least-squares weight."""
    nargs = 2
    symbol = 'min'
    unique_args = True
    min_nargs = 2
    density_safe = False

    def __init__(self, *args, **kwargs):
        super(Min, self).__init__(*args, **kwargs)
        self._variable = sorted(self._variable)

    @staticmethod
    def cummin(r):
        """Element-wise minimum of a list of vectors."""
        return au.cummin(r)

    def raw_outputs(self, X):
        """Return the element-wise minimum of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [self.cummin(x) for x in hy]
            if hyt is not None:
                hr = [self.cummin(x) for x in hyt]
        else:
            r = self.cummin(hy)
            if hyt is not None:
                hr = self.cummin(hyt)
        return r, hr


class Max(Function1):
    """Element-wise maximum of its arguments (two by default, at least 2), scaled by a least-squares weight."""
    nargs = 2
    symbol = 'max'
    unique_args = True
    min_nargs = 2
    density_safe = True

    def __init__(self, *args, **kwargs):
        super(Max, self).__init__(*args, **kwargs)
        self._variable = sorted(self._variable)

    @staticmethod
    def cummax(r):
        """Element-wise maximum of a list of vectors."""
        return au.cummax(r)

    def raw_outputs(self, X):
        """Return the element-wise maximum of the arguments on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [self.cummax(x) for x in hy]
            if hyt is not None:
                hr = [self.cummax(x) for x in hyt]
        else:
            r = self.cummax(hy)
            if hyt is not None:
                hr = self.cummax(hyt)
        return r, hr


class Argmax(Function1):
    """Position of the argument with the largest value at each element, scaled by a least-squares weight."""
    nargs = 2
    symbol = 'argmax'
    unique_args = True
    min_nargs = 2
    density_safe = True

    @staticmethod
    def argop(r):
        """Position in the list of the largest value at each element of the vectors."""
        return au.argmax(r)

    def raw_outputs(self, X):
        """Return the position of the largest argument on the training and test sets, before the weight."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        hr = None
        if self._multiple_outputs:
            r = [self.argop(x) for x in hy]
            if hyt is not None:
                hr = [self.argop(x) for x in hyt]
        else:
            r = self.argop(hy)
            if hyt is not None:
                hr = self.argop(hyt)
        return r, hr


class Argmin(Argmax):
    """Position of the argument with the smallest value at each element, scaled by a least-squares weight."""
    nargs = 2
    symbol = 'argmin'
    unique_args = True
    min_nargs = 2
    density_safe = True

    @staticmethod
    def argop(r):
        """Position in the list of the smallest value at each element of the vectors."""
        return au.argmin(r)


class NaiveBayes(Function):
    """Gaussian naive Bayes over its arguments, with one output per class; classification only; symbol NB."""
    nargs = 2
    min_nargs = 2
    symbol = 'NB'
    density_safe = False
    unique_args = True
    regression = False
    orthogonal_selection = True

    def __init__(self, variable, naive_bayes=None, **kwargs):
        super(NaiveBayes, self).__init__(variable, **kwargs)
        self._variable = sorted(self._variable)
        self._naive_bayes = naive_bayes

    def hy2listM(self, X):
        """Return the training and test outputs of the argument nodes X as flat lists of vectors."""
        if self._multiple_outputs:
            hy = []
            for x in X:
                _ = x.hy
                if isinstance(_, list):
                    hy += _
                else:
                    hy.append(_)
            hyt = None
            if X[0].hy_test is not None:
                hyt = []
                for x in X:
                    _ = x.hy_test
                    if isinstance(_, list):
                        hyt += _
                    else:
                        hyt.append(_)
            return hy, hyt
        hy = [x.hy for x in X]
        hyt = None
        if X[0].hy_test is not None:
            hyt = [x.hy_test for x in X]
        return hy, hyt

    def w2dict(self):
        """Return the weight (class coefficients, used arguments and number of classes) with plain Python lists."""
        return [[[x1.tolist() for x1 in x] for x in self.weight[0]], self.weight[1], self.weight[2]]

    def set_weight(self, X):
        """Compute the per-class mean, variance and prior of each argument from the training set; False on failure."""
        if self.weight is not None:
            return True
        if self._naive_bayes is None:
            return False
        coef = self._naive_bayes.coef
        nclass = self._naive_bayes._nclass
        w = []
        v = []
        for k, x in enumerate(X):
            c = coef(x)
            if not naive_bayes_isfinite(c, nclass):
                continue
            w.append(c)
            v.append(k)
        if len(v) == 0:
            return False
        self.weight = [w, v, nclass]
        return True

    def eval(self, X):
        """Evaluate the node on X as the class log-likelihoods of a Gaussian naive Bayes classifier."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        if not self.set_weight(hy):
            return False
        weight, var, nclass = self.weight
        self.hy = NB([hy[x] for x in var], weight, nclass)
        # if self.height > 0:
        #     self.hy = self._normalize(self.hy)
        if hyt is not None:
            self.hy_test = NB([hyt[x] for x in var], weight, nclass)
            # if self.height > 0:
            #     self.hy_test = self._normalize(self.hy_test)
        return True

    @staticmethod
    def _normalize(hy):
        hy = [au.exp(x) for x in hy]
        den = au.cumsum(hy)
        hy = [au.mul_scalar(au.div(x, den), 2.0) - 1.0 for x in hy]
        return hy

    def normalize(self):
        """Replace the outputs by their softmax, rescaled to the range from -1 to 1."""
        self.hy = self._normalize(self.hy)
        [au.finite(x) for x in self.hy]


class NaiveBayesMN(NaiveBayes):
    """Multinomial naive Bayes over its arguments, with one output per class; classification only; symbol MN."""
    symbol = 'MN'
    density_safe = True

    def set_weight(self, X):
        """Compute the per-class log proportions and log priors of the arguments from the training set."""
        if self.weight is not None:
            return True
        if self._naive_bayes is None:
            return False
        coef = self._naive_bayes.coef_MN
        nclass = self._naive_bayes._nclass
        w = []
        v = []
        for k, x in enumerate(X):
            c = coef(x)
            if not naive_bayes_isfinite_MN(c, nclass):
                continue
            w.append(c)
            v.append(k)
        if len(v) == 0:
            return False
        self.weight = [w, v, nclass]
        return True

    def eval(self, X):
        """Evaluate the node on X as the unnormalized class probabilities of a multinomial naive Bayes classifier."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        if not self.set_weight(hy):
            return False
        weight, var, nclass = self.weight
        self.hy, stored = MN([hy[x] for x in var], weight, nclass)
        size = float(len(self.hy[0]))
        self._stored_density = [x / size for x in stored]
        if hyt is not None:
            self.hy_test = MN([hyt[x] for x in var], weight, nclass)[0]
        return True

    def normalize(self):
        """Divide each output by the sum over the classes and rescale it to the range from -1 to 1."""
        den = au.cumsum(self.hy)
        hy = [au.mul_scalar(au.div(x, den), 2.0) - 1.0 for x in self.hy]
        [au.finite(x) for x in hy]
        self.hy = hy


class MultipleVariables(Add):
    """Sum of all the input variables, each times a least-squares coefficient fitted jointly; symbol X."""
    symbol = 'X'

    def raw_outputs(self, X):
        """Return the outputs of all the variables on the training and test sets, before the weights."""
        r = [X[x].hy for x in self.variable]
        hr = None
        if X[0].hy_test is not None:
            hr = [X[x].hy_test for x in self.variable]
        return r, hr

    def set_weight(self, r):
        """Compute the joint least-squares coefficients of the variables r, per output if multiple."""
        if self.weight is None:
            if not self._multiple_outputs:
                ytr = [self._ytr]
                mask = [self._mask]
            else:
                ytr = self._ytr
                mask = self._mask
            W = []
            for _ytr, _mask in zip(ytr, mask):
                w = self.compute_weight(r, ytr=_ytr, mask=_mask)
                if w is None:
                    return False
                W.append(w)
            if not self._multiple_outputs:
                self.weight = W[0]
            else:
                self.weight = W
        return True

    def _mul(self, a, w):
        cumsum = au.cumsum
        if not isinstance(w, list):
            return cumsum([au.mul_scalar(x, y) for x, y in zip(a, w)])
        return [cumsum([au.mul_scalar(x, y1) for x, y1 in zip(a, y)])
                for y in w]

    def eval(self, X):
        """Evaluate the node on X as the weighted sum of all the variables on the training and test sets."""
        r, hr = self.raw_outputs(X)
        if isinstance(r, list):
            if self._finite:
                r = [au.finite(x) for x in r]
            else:
                r = [x for x in r]
        else:
            if self._finite:
                r = au.finite(r)
        if not self.set_weight(r):
            return False
        self.hy = self._mul(r, self.weight)
        if hr is not None:
            if isinstance(hr, list):
                if self._finite:
                    hr = [au.finite(x) for x in hr]
                else:
                    hr = [x for x in hr]
            else:
                if self._finite:
                    hr = au.finite(hr)
            self.hy_test = self._mul(hr, self.weight)
        return True


class Centroid(NaiveBayes):
    """Negative squared Euclidean distance to the class centroids of its arguments, one output per class; symbol Centroid."""
    symbol = 'Centroid'

    def __init__(self, variable, **kwargs):
        super(Centroid, self).__init__(variable, **kwargs)
        self._centroids = []

    def set_weight(self, hy):
        """Compute, from the training set, the negative mean of each argument in each class."""
        if self.weight is not None:
            return True
        naive = self._naive_bayes
        self.weight = centroid_coef(hy, naive._klass, naive._mask, naive._nclass)
        return True

    def w2dict(self):
        """Return the weight, one array per class, as plain Python lists."""
        return [x.tolist() for x in self.weight]

    def eval(self, X):
        """Evaluate the node on X as minus the squared distance of the arguments to each class centroid."""
        X = [X[x] for x in self.variable]
        hy, hyt = self.hy2listM(X)
        if not self.set_weight(hy):
            return False
        weight = self.weight
        self.hy = [au.mul_scalar(au.cumsum([au.sq(x + _w) for x, _w in
                                            zip(hy, w)]), -1.0) for w in weight]
        if hyt is not None:
            self.hy_test = [au.mul_scalar(au.cumsum([au.sq(x + _w) for x, _w
                                                     in zip(hyt, w)]), -1.0)
                            for w in weight]
        return True

    def normalize(self):
        """Replace each output by its exponential rescaled to the range from -1 to 1."""
        hy = [au.mul_scalar(au.exp(x), 2.0) - 1.0 for x in self.hy]
        [au.finite(x) for x in hy]
        self.hy = hy
