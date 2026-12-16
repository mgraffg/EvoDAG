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
from . import array_utils as au
from .utils import tonparray
from .cython_utils import fitness_SAE, Score


CLASSIFICATION_FITNESS = ('ER', 'macro-F1', 'BER', 'macro-Precision',
                          'DotF1', 'DotRecall', 'DotPrecision',
                          'DotRecallDotPrecision', 'F1',
                          'RecallDotPrecision', 'macro-RecallF1',
                          'accDotMacroF1',
                          'accuracy', 'g_recall_precision',
                          'g_precision', 'a_precision', 'g_recall',
                          'g_g_recall_precision', 'g_F1', 'a_F1')
"Names of the fitness functions of classification."

REGRESSION_FITNESS = ('RSE', 'RAE')
"""Names of the fitness functions of regression, the relative squared error
(the default) and the relative absolute error."""


def mask_mul(a, mask):
    "``a * mask``; the mask is an array or the scalar 1.0 (no validation set)"
    if isinstance(mask, np.ndarray):
        return au.mul(a, mask)
    return au.mul_scalar(a, mask)


class BaggingFitness(object):
    """Computes the fitness on the training and validation sets of the nodes created by an EvoDAG object."""
    def __init__(self, base=None):
        self._base = base
        self.assert_fitness_function()

    def assert_fitness_function(self):
        """Check that the fitness function of the base object is one of the supported ones.

        The names are those of ``CLASSIFICATION_FITNESS`` and
        ``REGRESSION_FITNESS``; the engine checks that the name matches the
        task.
        """
        base = self._base
        assert base._fitness_function in CLASSIFICATION_FITNESS + REGRESSION_FITNESS

    @property
    def nclasses(self):
        """Number of classes (3 for orthogonal or agreement selection in regression)."""
        try:
            return self._nclasses
        except AttributeError:
            if self._base.classifier:
                self._nclasses = self._base._labels.shape[0]
            elif (self._base._orthogonal_selection or
                  self._base._selection == 'agreement'):
                self._nclasses = 3
        return self._nclasses

    @property
    def score(self):
        """Score object used to compute the classification measures, created on first use."""
        try:
            return self._score
        except AttributeError:
            self._score = Score(self.nclasses)
        return self._score

    @property
    def min_class(self):
        """Index of the least frequent class, computed on first use."""
        try:
            return self._min_class
        except AttributeError:
            klass = tonparray(self._base._y_klass)
            c = [(klass == x).sum() for x in np.unique(klass)]
            self._min_class = np.argmin(c)
        return self._min_class

    def mask_fitness_BER(self, k):
        """Return the training mask that keeps the same number of validation examples in each class."""
        base = self._base
        k = k.argmax(axis=1)
        base._y_klass = k.astype(float)
        klass = np.unique(k)
        cnt = np.min([(k == x).sum() for x in klass]) * (1 - base._tr_fraction)
        cnt = int(np.floor(cnt))
        if cnt == 0:
            cnt = 1
        mask = np.ones_like(k, dtype=bool)
        mask_ts = np.zeros(k.shape[0])
        for i in klass:
            index = np.where(k == i)[0]
            np.random.shuffle(index)
            mask[index[:cnt]] = False
            mask_ts[index[cnt:]] = 1.0 / (1.0 * index[cnt:].shape[0] * klass.shape[0])
        base._mask_vs = (~mask).astype(float)
        base._mask_ts = mask_ts
        return mask

    def mask_fitness_function(self, k):
        """Return the training mask for the classes k, which depends on the fitness function."""
        base = self._base
        if base._fitness_function == 'BER':
            return self.mask_fitness_BER(k)
        elif base._fitness_function == 'macro-RecallF1':
            return self.mask_fitness_BER(k)
        k = k.argmax(axis=1)
        base._y_klass = k.astype(float)
        cnt = k.shape[0] * (1 - base._tr_fraction)
        cnt = int(np.floor(cnt))
        if cnt == 0:
            cnt = 1
        mask = np.ones_like(k, dtype=bool)
        mask_ts = np.zeros(k.shape[0])
        index = np.arange(k.shape[0])
        nklass = np.unique(k).shape[0]
        for i in range(base._number_tries_feasible_ind):
            np.random.shuffle(index)
            _count = np.unique(k[index[cnt:]], return_counts=True)[1]
            if _count.shape[0] == nklass and np.all(_count > 0):
                break
        mask[index[:cnt]] = False
        mask_ts[index[cnt:]] = 1.0
        base._mask_vs = (~mask).astype(float)
        base._mask_ts = mask_ts / mask_ts.sum()
        return mask

    def set_classifier_mask(self, v, base_mask=True):
        """Computes the mask used to create the training and validation set"""
        base = self._base
        v = tonparray(v)
        a = np.unique(v)
        if a[0] != -1 or a[1] != 1:
            raise RuntimeError("The labels must be -1 and 1 (%s)" % a)
        mask = np.zeros_like(v)
        cnt = min([(v == x).sum() for x in a]) * base._tr_fraction
        cnt = int(round(cnt))
        for i in a:
            index = np.where((v == i) & base_mask)[0]
            np.random.shuffle(index)
            mask[index[:cnt]] = True
        base._mask = mask.astype(float)
        # read-only: compute_weight remembers what it derives from a mask
        base._mask.flags.writeable = False
        return np.array(v, dtype=float)

    def transform_to_mo(self, v):
        """Convert the labels v into a matrix with one column per class, with 1 for the class and -1 otherwise."""
        base = self._base
        klass = base._labels
        y = np.empty((v.shape[0], klass.shape[0]))
        y.fill(-1)
        for i, k in enumerate(klass):
            mask = k == v
            y[mask, i] = 1
        return y

    def multiple_outputs_cl(self, v):
        """Set the targets, masks and labels of the base object for a classification with multiple outputs."""
        base = self._base
        if isinstance(v, list):
            assert len(v) == base._labels.shape[0]
            v = np.array([tonparray(x) for x in v]).T
        else:
            v = tonparray(v)
            v = self.transform_to_mo(v)
        base_mask = self.mask_fitness_function(v)
        mask = []
        ytr = []
        y = []
        for _v in v.T:
            _v = np.array(_v, dtype=float)
            self.set_classifier_mask(_v, base_mask)
            mask.append(base._mask)
            ytr.append(_v * base._mask)
            y.append(_v)
            base._y = _v
        base._ytr = ytr
        base._y = y
        base._mask = mask

    def set_regression_mask(self, v):
        """Computes the mask used to create the training and validation set"""
        base = self._base
        index = np.arange(v.shape[0])
        np.random.shuffle(index)
        ones = np.ones(v.shape[0])
        ones[index[int(base._tr_fraction * v.shape[0]):]] = 0
        base._mask = ones
        base._mask.flags.writeable = False

    def test_regression_mask(self, v):
        """Test whether the average prediction is different than zero"""
        base = self._base
        m = np.fabs(base._mask - 1.0)
        x = au.mul(v, m)
        b = au.sq_sum(x + -au.sum(x) / x.shape[0])
        return b != 0

    def test_regression_mask_tr(self, v):
        """Test whether the denominator of the fitness on the training part differs from zero.

        It is false when the target is constant on the training part, where
        the relative error (RSE or RAE) would not be defined.
        """
        base = self._base
        return self._regression_denominator(v, base._mask) != 0

    def regression_mask_ok(self, v, validation=True):
        """Whether the current mask gives a training and a validation part on which the fitness is defined.

        Returns ``None`` when the parts are suitable and the error message
        otherwise. The validation part is tested first, and only when
        ``validation`` is true (the engine passes false when ``tr_fraction``
        is 1 with a single output).
        """
        base = self._base
        if validation and not self.test_regression_mask(v):
            return "Unsuitable validation set (RSE: average equals zero)"
        if not self.test_regression_mask_tr(v):
            return "Unsuitable training set (%s: the target is constant on it)" % base._fitness_function
        return None

    def _regression_denominator(self, y, m):
        """Denominator of the relative error of the target y on the training part m (1 inside, 0 outside).

        It is the spread of ``y`` around its mean on the examples of the
        part: the sum of the squared deviations for RSE, of their absolute
        values for RAE. ``m`` may be the scalar 1.0 (no validation part).
        """
        y = np.asarray(y, dtype=float)
        if isinstance(m, np.ndarray):
            y = y[np.flatnonzero(m)]
        if y.shape[0] == 0:
            return 0.0
        y = np.ascontiguousarray(y)
        d = y + -au.sum(y) / y.shape[0]
        if self._base._fitness_function == 'RAE':
            return au.sum(np.fabs(d))
        return au.sq_sum(d)

    def _regression_denominators_tr(self):
        """Denominators of the training part, one per output, computed once per mask."""
        base = self._base
        mask = base._mask
        y = base._y
        if not isinstance(mask, list):
            mask = [mask]
            y = [y]
        cache = getattr(self, '_den_tr_cache', None)
        if (cache is not None and len(cache[0]) == len(mask) and
                all(a is b for a, b in zip(cache[0], mask)) and
                all(a is b for a, b in zip(cache[1], y))):
            return cache[2]
        den = [self._regression_denominator(_y, _m) for _y, _m in zip(y, mask)]
        self._den_tr_cache = (list(mask), list(y), den)
        return den

    def multiple_outputs_regression(self, v):
        """Set the targets and masks of the base object for a regression with multiple outputs."""
        base = self._base
        assert isinstance(v, list)
        v = np.array([tonparray(x) for x in v]).T
        mask = []
        ytr = []
        y = []
        for _v in v.T:
            _v = np.array(_v, dtype=float)
            for _ in range(base._number_tries_feasible_ind):
                self.set_regression_mask(_v)
                msg = self.regression_mask_ok(_v, validation=True)
                if msg is None:
                    break
            if msg is not None:
                raise RuntimeError(msg)
            mask.append(base._mask)
            ytr.append(_v * base._mask)
            y.append(_v)
            base._y = _v
        base._ytr = ytr
        base._y = y
        base._mask = mask

    def del_error(self, v):
        """Remove the temporary validation error stored in the node v, if any."""
        try:
            delattr(v, '_error')
        except AttributeError:
            pass

    def fitness(self, v):
        """Fitness function in the training set.

        In regression it is minus the relative error chosen by
        ``fitness_function`` on the training part, averaged over the outputs:
        RSE (default), ``sum((y - hy)**2) / sum((y - mean(y))**2)``, or RAE,
        ``sum(|y - hy|) / sum(|y - mean(y)|)``, with the sums and the mean
        over the examples of the training part.
        """
        base = self._base
        if base._classifier:
            if base._multiple_outputs:
                hy = au.argmax(v.hy)
                fit_func = base._fitness_function
                if fit_func == 'macro-F1' or fit_func == 'a_F1':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.a_F1(base._y_klass, hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'DotF1' or fit_func == 'g_F1':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.g_F1(base._y_klass, hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'DotRecallDotPrecision' or fit_func == 'g_g_recall_precision':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.g_g_recall_precision(base._y_klass, hy,
                                                               base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'BER' or fit_func == 'a_recall':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.a_recall(base._y_klass, hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'DotRecall' or fit_func == 'g_recall':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.g_recall(base._y_klass, hy,
                                                   base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'macro-Precision' or fit_func == 'a_precision':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.a_precision(base._y_klass, hy,
                                                      base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'DotPrecision' or fit_func == 'g_precision':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.g_precision(base._y_klass, hy,
                                                      base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'accDotMacroF1':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.accDotMacroF1(base._y_klass, hy,
                                                        base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'macro-RecallF1':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.macroRecallF1(base._y_klass, hy,
                                                        base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'F1':
                    f1_score = self.score
                    f1_index = self._base._F1_index
                    index = self.min_class if f1_index < 0 else f1_index
                    mf1, mf1_v = f1_score.F1(index, base._y_klass,
                                             hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'RecallDotPrecision' or fit_func == 'g_recall_precision':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.g_recall_precision(self.min_class,
                                                             base._y_klass,
                                                             hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                elif fit_func == 'ER' or fit_func == 'accuracy':
                    f1_score = self.score
                    mf1, mf1_v = f1_score.accuracy(base._y_klass,
                                                   hy, base._mask_ts_index)
                    v._error = mf1_v - 1
                    v.fitness = mf1 - 1
                else:
                    raise RuntimeError('Unknown fitness function %s' % base._fitness_function)
            else:
                v.fitness = -au.SSE(base._ytr, mask_mul(v.hy, base._mask))
        else:
            # minus the relative error (RSE or RAE) on the training part
            error = au.SAE if base._fitness_function == 'RAE' else au.SSE
            den = self._regression_denominators_tr()
            if base._multiple_outputs:
                _ = np.mean([error(a, au.mul(b, c)) / d
                             for a, b, c, d in zip(base._ytr, v.hy, base._mask, den)])
                v.fitness = - _
            else:
                v.fitness = -error(base._ytr, mask_mul(v.hy, base._mask)) / den[0]

    def fitness_vs(self, v):
        """Fitness function in the validation set.

        In classification it is the measure of ``fitness_function`` computed
        by ``fitness`` on the validation part. In regression it is minus the
        relative error chosen by ``fitness_function`` on the validation part,
        ``RSE`` (default) or ``RAE``, averaged over the outputs. The formula
        of RSE is the one the validation fitness has always had, and RAE is
        its absolute-error analogue: with ``m`` the validation mask and
        ``x = y * m``, the error between ``x`` and ``hy * m`` is divided by
        the spread of ``x`` around ``sum(x) / len(x)``, taken over all the
        entries (the zeros outside the part included).
        """
        base = self._base
        if base._classifier:
            if base._multiple_outputs:
                v.fitness_vs = v._error
                # if base._fitness_function == 'macro-F1':
                #     v.fitness_vs = v._error
                # elif base._fitness_function == 'BER':
                #     v.fitness_vs = v._error
                # elif base._fitness_function == 'macro-Precision':
                #     v.fitness_vs = v._error
                # elif base._fitness_function == 'accDotMacroF1':
                #     v.fitness_vs = v._error
                # elif base._fitness_function == 'macro-RecallF1':
                #     v.fitness_vs = v._error
                # elif base._fitness_function == 'F1':
                #     v.fitness_vs = v._error
                # else:
                #     v.fitness_vs = - v._error.dot(base._mask_vs) / base._mask_vs.sum()
            else:
                _ = np.fabs(au.sign(base.y - au.sign(v.hy)))
                v.fitness_vs = -au.sum(au.mul(_, base._mask_vs))
        else:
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
                if base._fitness_function == 'RAE':
                    a = au.SAE(x, y)
                    b = au.sum(np.fabs(x + -au.sum(x) / x.shape[0]))
                else:
                    a = au.SSE(x, y)
                    b = au.sq_sum(x + -au.sum(x) / x.shape[0])
                fit.append(-a / b)
            v.fitness_vs = np.mean(fit)

    def set_fitness(self, v):
        """Set the fitness to a new node.
        Returns false in case fitness is not finite"""
        base = self._base
        self.fitness(v)
        if not np.isfinite(v.fitness):
            self.del_error(v)
            return False
        if base._tr_fraction < 1:
            self.fitness_vs(v)
            if not np.isfinite(v.fitness_vs):
                self.del_error(v)
                return False
        self.del_error(v)
        return True
        
