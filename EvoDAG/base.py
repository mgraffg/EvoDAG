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
import logging
from . import array_utils as au
from .node import Variable
from .node import Add, Mul, Div, Fabs, Exp, Sqrt, Sin, Cos, Log1p
from .node import Sq, Min, Max
from .node import Atan2, Hypot, Acos, Asin, Atan, Tan, Cosh, Sinh
from .node import Tanh, Acosh, Asinh, Atanh, Expm1, Log, Log2, Log10
from .node import Lgamma, Sign, Ceil, Floor, NaiveBayes, NaiveBayesMN
from .node import Centroid, PowMul
from .model import Model
from .population import SteadyState
from .utils import tonparray
from .function_selection import FunctionSelection
from .naive_bayes import NaiveBayes as NB
from .bagging_fitness import BaggingFitness, mask_mul
from .bagging_fitness import CLASSIFICATION_FITNESS, REGRESSION_FITNESS
import warnings
import time
import importlib
import inspect

_SELECTIONS = ('fitness', 'random', 'agreement', 'cosine', 'pearson',
               'angle', 'novelty')
_HEURISTICS = _SELECTIONS[2:]
_FIRST_SELECTIONS = ('random', 'fitness')
_HEURISTIC_FUNCTIONS = ('tailored', 'all')
_ANGLE_CANDIDATES = 10


class EvoDAG(object):
    """The EvoDAG search engine, also exported as ``RGP`` and ``RootGP``.

    It runs one evolution: it builds an initial population of simple
    individuals, creates one offspring at a time with the least-squares
    crossover (PrXO), and stops by early stopping on a validation split. After
    ``fit`` call ``model`` to obtain the fitted model. The class with the
    scikit-learn-like interface that wraps a single model is
    ``EvoDAG.model.EvoDAG`` (a different class with the same name), and the
    ensemble is ``EvoDAG.EvoDAGE``.

    Most users create the engine with ``init``, which reads the default
    parameters from ``EvoDAG/conf/default_parameters.json`` (or
    ``default_parameters_r.json``), instead of calling the constructor, whose
    own defaults differ from that file. The defaults documented below are
    those of the constructor; where the configuration file has another value
    it is given as "Key ``name`` (value)". In particular the classification
    file is the configuration ``rnd-rnd`` of the selection experiments, the
    best ranked with the scikit-learn interface (``selection`` ``"random"``,
    ``negative_selection`` false and ``fitness_function`` ``"macro-F1"``; the
    keys ``first_selection`` ``"random"`` and ``heuristic_functions``
    ``"tailored"`` stay in the file but only the heuristics read them), and
    the regression file is the configuration ``prs-fit`` of the regression
    experiments (``selection`` ``"pearson"``, ``negative_selection`` true,
    ``first_selection`` ``"random"``, ``heuristic_functions`` ``"tailored"``,
    ``random_generations`` 0 and ``fitness_function`` ``"RSE"``), whereas the
    constructor keeps the selection by fitness (its fitness is ``"macro-F1"``
    as well).

    Parameters
    ----------
    generations : int or float, optional
        Maximum number of generations; one generation is ``popsize``
        offspring. ``None`` or ``numpy.inf`` (the default) means no limit.
        Key ``generations`` of the default parameters (``null``).
    popsize : int, optional
        Number of individuals in the population (default 10000). Key
        ``popsize`` (4000). The string ``"nvar"`` sets it to the number of
        inputs plus the number of input functions.
    seed : int, optional
        Seed of the pseudo-random numbers (default 0). Key ``seed``.
    tournament_size : int, optional
        Individuals drawn in each tournament, for the arguments and for the
        individual that leaves (default 2). Key ``tournament_size``.
    early_stopping_rounds : int, optional
        The run stops when this many offspring were created without
        improving the early stopping individual (the best on the validation
        split). A negative value, the default, means ``popsize``. Key
        ``early_stopping_rounds`` (4000).
    function_set : list, optional
        Classes of ``EvoDAG.node`` that may be used to create offspring
        (default: all of them except the opt-in ``PowMul``). ``init``
        builds it from the function keys of the parameters (``Add``,
        ``Mul``, ...; see ``function_registry``).
    tr_fraction : float, optional
        Proportion of the data used for training when it is split into the
        training and the validation part (default 0.5). With 1 there is no
        validation set and ``generations`` must be finite. Key
        ``tr_fraction``.
    population_class : class or str, optional
        ``SteadyState`` (default) or ``Generational``, or its name. Key
        ``population_class``.
    negative_selection : bool, optional
        If true (default) the individual replaced by an offspring is the
        worst of a tournament; if false it is chosen at random. Key
        ``negative_selection`` (false in the classification file, true in
        the regression one).
    number_tries_feasible_ind : int, optional
        Attempts to find a valid individual before giving up (default 30).
    time_limit : float, optional
        Seconds after which the evolution stops (default ``None``, no
        limit). Key ``time_limit`` (3600).
    unique_individuals : bool, optional
        Reject offspring that repeat a function applied to the same
        arguments (default true). Key ``unique_individuals`` (false).
    classifier : bool, optional
        Classification if true (default), regression otherwise. Key
        ``classifier``.
    labels : array_like, optional
        The class labels; by default they are taken from ``y`` in ``fit``.
    all_inputs : bool, optional
        Create initial individuals until every input has been used instead
        of until the population has ``popsize`` individuals (default
        false). Key ``all_inputs`` (true).
    random_generations : int, optional
        Number of generations in which the arguments are drawn at random
        instead of by tournament on fitness (default 0). Key
        ``random_generations`` (0).
    fitness_function : str, optional
        The measure used as fitness on the training part and on the
        validation part. In classification the default is ``"macro-F1"``
        and the options are described in the Parameters page of the user
        guide. In regression it is ``"RSE"`` (relative squared error, the
        default) or ``"RAE"`` (relative absolute error); a classification
        measure (for example ``"ER"``) is replaced by ``"RSE"`` with a
        ``UserWarning``, and a regression measure in classification raises
        ``ValueError``. ``None`` (the default) selects the default of the
        task. Key ``fitness_function`` (``"macro-F1"`` in the
        classification file, ``"RSE"`` in the regression one).
    orthogonal_selection : bool, optional
        Choose the arguments of the sum, Naive Bayes and Centroid by the
        smallest agreement with the first argument (default false). Not a key
        of the default parameters files since both files set ``selection``.
        Ignored when ``selection`` is given.
    orthogonal_dot_selection : bool, optional
        Choose those arguments by the smallest dot product with the first
        argument (default false). Not in the default parameters. It has
        no effect while ``orthogonal_selection`` is true, which has
        precedence. Ignored when ``selection`` is given.
    selection : str, optional
        How the arguments (parents) of an offspring are chosen (default
        ``None``). ``None`` keeps the behaviour driven by
        ``orthogonal_selection`` and ``orthogonal_dot_selection``. Otherwise
        it is one of ``"fitness"`` (tournament on fitness), ``"random"``,
        ``"agreement"``, ``"cosine"``, ``"pearson"``, ``"angle"`` (Angle-Driven
        Selection) and ``"novelty"`` (Novelty Search, classification and
        ``SteadyState`` only), the schemes of the selection paper. It takes
        precedence over the two ``orthogonal_*`` booleans, which are then
        ignored. With a heuristic (the last five), the functions it does
        not apply to get their arguments at random. Key ``selection``
        (``"random"`` in the classification file, ``"pearson"`` in the
        regression one).
    first_selection : str, optional
        How the first (reference) individual of ``"agreement"``,
        ``"cosine"``, ``"pearson"`` and ``"angle"`` is chosen: ``"random"``
        (default) or ``"fitness"`` (tournament). The reference is the first
        argument of the function. Key ``first_selection`` (``"random"`` in
        both files).
    heuristic_functions : str, optional
        ``"tailored"`` (default): the heuristic is applied only to the
        functions it was designed for (the sum, the two Naive Bayes and the
        Nearest Centroid); ``"all"``: to every function with more than one
        argument. Key ``heuristic_functions`` (``"tailored"`` in both
        files).
    min_density : float, optional
        When the average fraction of non-zero values in the population is
        below it, only density safe functions are used (default 0.8). Key
        ``min_density``.
    multiple_outputs : bool, optional
        Whether the individuals have several outputs (default false); it is
        always on in classification. Key ``multiple_outputs``.
    function_selection : bool, optional
        Choose the function of each offspring by a tournament on the
        average fitness of the offspring it produced, instead of at random
        (default true). Key ``function_selection``.
    fs_tournament_size : int, optional
        Size of that tournament (default 2). Key ``fs_tournament_size``.
    finite : bool, optional
        Replace the non-finite values of the inputs by zero (default true).
        Key ``finite``.
    pr_variable : float, optional
        Probability that an initial individual is a single input variable
        and not an input function (default 0.33). Key ``pr_variable`` (0.9).
    share_inputs : bool, optional
        Kept for compatibility; it has no effect (default false). Key
        ``share_inputs``.
    input_functions : list, optional
        Classes (or names) among ``NaiveBayes``, ``NaiveBayesMN``,
        ``Centroid`` and ``MultipleVariables`` used to create the initial
        individuals that combine inputs (default ``None``). Key
        ``input_functions``.
    F1_index : int, optional
        Class used by ``fitness_function="F1"``; -1 (default) is the
        smallest class.
    use_all_vars_input_functions : bool, optional
        Create first one individual per input function over all the
        variables (default false). Key ``use_all_vars_input_functions``
        (true).
    remove_raw_inputs : bool, optional
        Free the training inputs once the initial population exists
        (default true).
    probability_calibration : class, optional
        A class with the ``fit``/``predict_proba`` interface of
        scikit-learn used to calibrate probabilities (default ``None``).
    **kwargs
        Ignored; they are kept in the instance. This is how keys of the
        parameters that are not arguments (for example ``Argmax``) are
        accepted.

    Examples
    --------
    >>> import numpy as np
    >>> from EvoDAG import RGP
    >>> rng = np.random.RandomState(0)
    >>> X = rng.randn(100, 3)
    >>> y = (X[:, 0] > 0).astype(int)
    >>> engine = RGP.init(popsize=50, early_stopping_rounds=50, seed=0)
    >>> model = engine.fit(X, y).model()
    >>> bool((model.predict(X) == y).mean() > 0.8)
    True
    """

    def __init__(self, generations=np.inf, popsize=10000,
                 seed=0, tournament_size=2,
                 early_stopping_rounds=-1,
                 function_set=[Add, Mul, Div, Fabs,
                               Exp, Sqrt, Sin, Cos, Log1p,
                               Sq, Min, Max, Atan2, Hypot, Acos, Asin, Atan,
                               Tan, Cosh, Sinh, Tanh, Acosh, Asinh, Atanh,
                               Expm1, Log, Log2, Log10, Lgamma, Sign,
                               Ceil, Floor, NaiveBayes, NaiveBayesMN, Centroid],
                 tr_fraction=0.5, population_class=SteadyState,
                 negative_selection=True,
                 number_tries_feasible_ind=30, time_limit=None,
                 unique_individuals=True, classifier=True,
                 labels=None, all_inputs=False, random_generations=0,
                 fitness_function=None, orthogonal_selection=False, orthogonal_dot_selection=False,
                 min_density=0.8, multiple_outputs=False, function_selection=True,
                 fs_tournament_size=2, finite=True, pr_variable=0.33,
                 share_inputs=False, input_functions=None, F1_index=-1,
                 use_all_vars_input_functions=False, remove_raw_inputs=True,
                 probability_calibration=None,
                 selection=None, first_selection='random',
                 heuristic_functions='tailored', **kwargs):
        self._selection = selection
        self._first_selection = first_selection
        self._heuristic_functions = heuristic_functions
        self._remove_raw_inputs = remove_raw_inputs
        self._fitness_function = self._check_fitness_function(fitness_function,
                                                              classifier)
        self._bagging_fitness = BaggingFitness(base=self)
        generations = np.inf if generations is None else generations
        self._pr_variable = pr_variable
        self._share_inputs = share_inputs
        self._finite = finite
        self._generations = generations
        self._popsize = popsize
        self._classifier = classifier
        self._number_tries_feasible_ind = number_tries_feasible_ind
        self._unfeasible_counter = 0
        self._negative_selection = negative_selection
        self._number_tries_unique_args = 3
        self._tr_fraction = tr_fraction
        if early_stopping_rounds is not None and early_stopping_rounds < 0:
            early_stopping_rounds = popsize
        self._early_stopping_rounds = early_stopping_rounds
        self._tournament_size = tournament_size
        self._seed = seed
        self._labels = labels
        self._multiclass = False
        self._function_set = function_set
        self._function_selection = function_selection
        self._fs_tournament_size = fs_tournament_size
        density_safe = [k for k, v in enumerate(function_set) if v.density_safe]
        self._function_selection_ins = FunctionSelection(nfunctions=len(self._function_set),
                                                         seed=seed,
                                                         tournament_size=self._fs_tournament_size,
                                                         nargs=map(lambda x: x.nargs,
                                                                   function_set),
                                                         density_safe=density_safe)
        self._min_density = min_density
        self._function_selection_ins.min_density = self._min_density
        self._time_limit = time_limit
        self._init_time = time.time()
        self._random_generations = random_generations
        if not inspect.isclass(population_class):
            pop = importlib.import_module('EvoDAG.population')
            population_class = getattr(pop, population_class)
        self._set_input_functions(input_functions)
        self._population_class = population_class
        self._check_selection(classifier)
        np.random.seed(self._seed)
        self._unique_individuals = unique_individuals
        self._unique_individuals_set = set()
        self._logger = logging.getLogger('EvoDAG')
        self._all_inputs = all_inputs
        if self._generations == np.inf and tr_fraction == 1:
            raise RuntimeError("Infinite evolution, set generations\
            or tr_fraction < 1 ")
        self._multiple_outputs = multiple_outputs
        self._F1_index = F1_index
        self._use_all_vars_input_functions = use_all_vars_input_functions
        self._probability_calibration = probability_calibration
        self._orthogonal_selection = orthogonal_selection
        self._orthogonal_dot_selection = orthogonal_dot_selection
        # orthogonal_selection is only implemented for classification
        # if self._orthogonal_selection:
        #     assert self._classifier
        self._extras = kwargs
        if self._time_limit is not None:
            self._logger.info('Time limit: %0.2f' % self._time_limit)

    @staticmethod
    def _check_fitness_function(fitness_function, classifier):
        """The fitness function for the task: the default when it is ``None``.

        In classification the default is ``"macro-F1"`` and a regression
        measure raises ``ValueError``. In regression the default is
        ``"RSE"``; a classification measure is replaced by ``"RSE"`` with a
        ``UserWarning``. Unknown names are rejected by ``BaggingFitness``.
        """
        if classifier:
            if fitness_function is None:
                return 'macro-F1'
            if fitness_function in REGRESSION_FITNESS:
                raise ValueError("fitness_function %r is a regression measure; "
                                 "use it with classifier=False" % fitness_function)
            return fitness_function
        if fitness_function is None:
            return 'RSE'
        if fitness_function in CLASSIFICATION_FITNESS:
            warnings.warn("fitness_function %r is a classification measure; "
                          "the regression uses 'RSE'" % fitness_function,
                          UserWarning, stacklevel=3)
            return 'RSE'
        return fitness_function

    def _set_input_functions(self, input_functions):
        if input_functions is not None:
            if not isinstance(input_functions, list):
                input_functions = [input_functions]
            r = []
            for f in input_functions:
                if not inspect.isclass(f):
                    _ = importlib.import_module('EvoDAG.node')
                    f = getattr(_, f)
                    r.append(f)
                else:
                    r.append(f)
            self._input_functions = r
        else:
            self._input_functions = input_functions

    def get_params(self):
        """Parameters used to initialize the class.

        Returns
        -------
        dict
            The name and the current value of each argument of the
            constructor, so that ``clone`` can create an equivalent engine.

        Examples
        --------
        >>> from EvoDAG import RGP
        >>> params = RGP(popsize=20, seed=3).get_params()
        >>> params["popsize"], params["seed"]
        (20, 3)
        """
        import inspect
        a = inspect.getfullargspec(self.__init__).args
        out = dict()
        for key in a[1:]:
            value = getattr(self, "_%s" % key, None)
            out[key] = value
        return out

    def clone(self):
        """Clone the class without the population.

        Returns
        -------
        EvoDAG
            A new engine, not fitted, created with ``get_params``.
        """
        return self.__class__(**self.get_params())

    @property
    def classifier(self):
        "Whether it is a classification problem or not"
        return self._classifier

    @property
    def signature(self):
        "Instance file name"
        kw = self.get_params()
        keys = sorted(kw.keys())
        l = []
        for k in keys:
            n = k[0] + k[-1]
            v = kw[k]
            if k == 'function_set':
                v = "_".join([x.__name__[0] +
                              x.__name__[-1] +
                              str(x.nargs) for x in kw[k]])
            elif k == 'population_class':
                v = kw[k].__name__
            else:
                v = str(v)
            l.append('{0}_{1}'.format(n, v))
        return '-'.join(l)

    @property
    def popsize(self):
        """Population size"""
        return self._popsize

    @property
    def generations(self):
        """Number of generations"""
        return self._generations

    @property
    def X(self):
        """Features or variables used in the training and validation set"""
        return self._X

    @X.setter
    def X(self, v):
        self._X = Model.convert_features(v)
        self.nvar = len(self._X)

    @property
    def Xtest(self):
        "Features or variables used in the test set"
        return [x.hy_test for x in self.X]

    @Xtest.setter
    def Xtest(self, v):
        Model.convert_features_test_set(self.X, v)

    @property
    def y(self):
        """Dependent variable"""
        return self._y

    @y.setter
    def y(self, v):
        if isinstance(v, np.ndarray):
            v = np.array(v, dtype=float)
        if self.classifier:
            self._multiple_outputs = True
            if self._labels is None:
                self.nclasses(v)
            return self._bagging_fitness.multiple_outputs_cl(v)
        elif self._multiple_outputs:
            return self._bagging_fitness.multiple_outputs_regression(v)
        elif self._tr_fraction < 1:
            for i in range(self._number_tries_feasible_ind):
                self._bagging_fitness.set_regression_mask(v)
                msg = self._bagging_fitness.regression_mask_ok(v)
                if msg is None:
                    break
            if msg is not None:
                raise RuntimeError(msg)
        else:
            self._mask = 1.0
            msg = self._bagging_fitness.regression_mask_ok(v, validation=False)
            if msg is not None:
                raise RuntimeError(msg)
        self._ytr = mask_mul(v, self._mask)
        self._y = v

    @property
    def _mask_ts(self):
        "Mask of the training set (used by the metrics) and its positions"
        return self.__mask_ts

    @_mask_ts.setter
    def _mask_ts(self, v):
        self.__mask_ts = v
        self._mask_ts_index = np.flatnonzero(v).astype(np.uint32)

    @property
    def function_set(self):
        "List containing the functions used to create the individuals"
        return self._function_set

    @property
    def nvar(self):
        """Number of features or variables"""
        return self._nvar

    @nvar.setter
    def nvar(self, v):
        self._nvar = v

    @property
    def naive_bayes(self):
        """Naive Bayes statistics of the training part, shared by the classifier nodes.

        ``None`` in regression.
        """
        try:
            return self._naive_bayes
        except AttributeError:
            if hasattr(self, '_y_klass'):
                self._naive_bayes = NB(mask=self._mask_ts, klass=self._y_klass,
                                       nclass=self._labels.shape[0])
            else:
                self._naive_bayes = None
        return self._naive_bayes

    @property
    def population(self):
        "Class containing the population and all the individuals generated"
        try:
            return self._p
        except AttributeError:
            self._p = self._population_class(base=self,
                                             tournament_size=self._tournament_size,
                                             classifier=self.classifier,
                                             labels=self._labels,
                                             es_extra_test=self.es_extra_test,
                                             popsize=self._popsize,
                                             random_generations=self._random_generations,
                                             negative_selection=self._negative_selection)
            return self._p

    @property
    def init_popsize(self):
        """Number of individuals created before the evolution proper starts."""
        if self._all_inputs:
            return self._init_popsize
        return self.popsize

    def es_extra_test(self, v):
        """This function is called from population before setting
        the early stopping individual and after the comparisons with
        the validation set fitness"""
        return True

    def _random_leaf(self, var):
        v = Variable(var, ytr=self._ytr, finite=self._finite, mask=self._mask,
                     naive_bayes=self.naive_bayes)
        if not v.eval(self.X):
            return None
        if not v.isfinite():
            return None
        if not self._bagging_fitness.set_fitness(v):
            return None
        return v

    def random_leaf(self):
        "Returns a random variable with the associated weight"
        for i in range(self._number_tries_feasible_ind):
            var = np.random.randint(self.nvar)
            v = self._random_leaf(var)
            if v is None:
                continue
            return v
        raise RuntimeError("Could not find a suitable random leaf")

    def unique_individual(self, v):
        "Test whether v has not been explored during the evolution"
        return v not in self._unique_individuals_set

    def unfeasible_offspring(self):
        """Count a rejected offspring (it also counts for early stopping) and return ``None``."""
        self._unfeasible_counter += 1
        return None

    def _random_offspring(self, func, args):
        f = func(args, ytr=self._ytr, naive_bayes=self.naive_bayes,
                 finite=self._finite, mask=self._mask)
        if self._unique_individuals:
            sig = f.signature()
            if self.unique_individual(sig):
                self._unique_individuals_set.add(sig)
            else:
                return self.unfeasible_offspring()
        f.height = max([self.population.hist[x].height for x in args]) + 1
        if not f.eval(self.population.hist):
            return self.unfeasible_offspring()
        if not f.isfinite():
            return self.unfeasible_offspring()
        if not self._bagging_fitness.set_fitness(f):
            return self.unfeasible_offspring()
        return f

    def _regression_index(self):
        """Positions of the training examples of the mask as ``uint32``; the
        mask does not change during a fit, so it is computed once for each."""
        cache = getattr(self, '_regression_index_cache', None)
        if cache is None or cache[0] is not self._mask:
            index = np.flatnonzero(self._mask).astype(np.uint32)
            cache = self._regression_index_cache = (self._mask, index)
        return cache[1]

    def _get_args_orthogonal(self, first):
        vars = self.population.random()
        pop = self.population.population
        accuracy = self._bagging_fitness.score._accuracy_index
        if self.classifier:
            index = self._mask_ts_index
            fit = [(k, accuracy(first, pop[x].labels(), index))
                   for k, x in enumerate(vars)]
        else:
            index = self._regression_index()
            fit = [(k, accuracy(first, pop[x].labels(False), index))
                   for k, x in enumerate(vars)]
        fit = min(fit, key=lambda x: x[1])
        index = fit[0]
        return vars[index]

    def get_args_orthogonal(self, func):
        """Select the arguments of ``func`` by agreement with the first one.

        The first argument is chosen with the population tournament; each
        other one is the individual, among ``tournament_size`` drawn at
        random, whose predicted labels agree least with those of the first
        argument on the training part. Returns the list of positions in the
        population of the arguments, the first argument first, or ``None`` if
        there are fewer than ``func.min_nargs``.
        """
        first = self.population.tournament()
        args = {first: 1}
        res = [first]
        first = self.population.population[first].labels(self.classifier)
        sel = self._get_args_orthogonal
        n_tries = self._number_tries_unique_args
        for j in range(func.nargs - 1):
            k = sel(first)
            for _ in range(n_tries):
                if k not in args:
                    args[k] = 1
                    res.append(k)
                    break
                else:
                    k = sel(first)
        if len(res) < func.min_nargs:
            return None
        return res

    def _get_args_orthogonal_dot(self, first_hy):    
        vars = self.population.random()
        pop = self.population.population
        if self.classifier:
            mask = self._mask_ts
        else:
            mask = self._mask
            
        if isinstance(first_hy,list):
            prod = []
            for k,x in enumerate(vars):  
                pvalue = 0
                for i in range(len(first_hy)):
                    pvalue+= au.dot(au.mul(pop[x].hy[i], mask), first_hy[i])
                prod.append( (k,pvalue) )
        else:
            prod = [(k, au.dot(au.mul(pop[x].hy, mask), first_hy)) for k, x in enumerate(vars)]
        
        prod = min(prod, key=lambda x: x[1])
        index = prod[0]
        return vars[index]
    
    def get_args_orthogonal_dot(self, func):
        """Select the arguments of ``func`` by the smallest dot product with the first one.

        Same procedure as ``get_args_orthogonal`` but the measure is the
        dot product of the masked outputs. Returns the list of positions of
        the arguments, the first argument first, or ``None`` if there are too
        few.
        """
        first = self.population.tournament()
        args = {first: 1}
        if self.classifier:
            mask = self._mask_ts
        else:
            mask = self._mask
        if isinstance(self.population.population[first].hy,list):
            first_hy = []
            for i in range(len(self.population.population[first].hy)):
                first_hy.append(au.mul(self.population.population[first].hy[i], mask))
        else:
            first_hy = au.mul(self.population.population[first].hy, mask)
            
        res = [first]
        sel = self._get_args_orthogonal_dot
        n_tries = self._number_tries_unique_args
        for j in range(func.nargs - 1):
            k = sel(first_hy)
            for _ in range(n_tries):
                if k not in args:
                    args[k] = 1
                    res.append(k)
                    break
                else:
                    k = sel(first_hy)
        try:
            min_nargs = func.min_nargs
        except AttributeError:
            min_nargs = func.nargs
        if len(res) < min_nargs:
            return None
        return res
    
    def get_unique_args(self, func):
        """Select up to ``func.nargs`` different arguments by tournament.

        Returns the list of positions in the population, or ``None`` when
        fewer than ``func.min_nargs`` different ones were found.
        """
        args = {}
        res = []
        p_tournament = self.population.tournament
        n_tries = self._number_tries_unique_args
        for j in range(func.nargs):
            k = p_tournament()
            for _ in range(n_tries):
                if k not in args:
                    args[k] = 1
                    res.append(k)
                    break
                else:
                    k = p_tournament()
        if len(res) < func.min_nargs:
            return None
        return res

    def get_args(self, func):
        """Select the arguments of function ``func`` according to the selection parameters.

        It uses the agreement or the dot product heuristic when they are on
        and ``func`` supports them, the tournament with distinct arguments
        for functions that require them, and the plain tournament otherwise.
        When ``selection`` is not ``None`` it returns
        ``_get_args_selection(func)`` and the rest does not apply.
        Returns a list of positions in the population or ``None``.
        """
        if self._selection is not None:
            return self._get_args_selection(func)
        args = []
        if self._orthogonal_selection and func.orthogonal_selection:
            return self.get_args_orthogonal(func)
        if self._orthogonal_dot_selection and func.orthogonal_selection:
            return self.get_args_orthogonal_dot(func)
        if func.unique_args:
            return self.get_unique_args(func)
        try:
            min_nargs = func.min_nargs
        except AttributeError:
            min_nargs = func.nargs
        p_tournament = self.population.tournament
        for j in range(func.nargs):
            k = p_tournament()
            for _ in range(self._number_tries_unique_args):
                if k not in args:
                    break
                else:
                    k = p_tournament()
            args.append(k)
        if len(args) < min_nargs:
            return None
        return args

    def _check_selection(self, classifier):
        """Validate ``selection``, ``first_selection`` and ``heuristic_functions``."""
        for name, value, valid in (
                ('selection', self._selection, (None,) + _SELECTIONS),
                ('first_selection', self._first_selection, _FIRST_SELECTIONS),
                ('heuristic_functions', self._heuristic_functions,
                 _HEURISTIC_FUNCTIONS)):
            if value not in valid:
                raise ValueError("%s must be one of %s, not %r" %
                                 (name, ', '.join(map(repr, valid)), value))
        if self._selection == 'novelty':
            if not classifier:
                raise ValueError("selection='novelty' is only implemented "
                                 "for classification")
            if not issubclass(self._population_class, SteadyState):
                raise ValueError("selection='novelty' requires the "
                                 "SteadyState population")

    def _heuristic_applies(self, func):
        """Whether the selection heuristic is used to choose the arguments of ``func``."""
        return func.orthogonal_selection or (
            self._heuristic_functions == 'all' and func.nargs > 1)

    def _get_args_selection(self, func):
        """Select the arguments of ``func`` with the scheme of ``selection``.

        It is what ``get_args`` does when ``selection`` is not ``None``. The
        functions that the heuristic does not apply to get their arguments
        at random, except with ``selection="fitness"``.

        Examples
        --------
        >>> import numpy as np
        >>> from EvoDAG import RGP
        >>> from EvoDAG.node import Add
        >>> rng = np.random.RandomState(0)
        >>> X = rng.randn(60, 3)
        >>> y = (X[:, 0] > 0).astype(int)
        >>> engine = RGP.init(popsize=20, early_stopping_rounds=20, seed=0,
        ...                   selection='cosine')
        >>> _ = engine.fit(X, y)
        >>> args = engine._get_args_selection(Add)
        >>> isinstance(args, list) and len(args) == len(set(args))
        True
        """
        sel = self._selection
        if sel in _HEURISTICS and self._heuristic_applies(func):
            # outputs are finite but can exceed 1e154, so a squared norm can
            # overflow; the inf/nan is ignored (such an output contributes 0
            # to the cosine and to Pearson and pi/2 to the angle)
            with np.errstate(over='ignore', invalid='ignore'):
                return getattr(self, '_get_args_' + sel)(func)
        draw = (self.population.tournament if sel == 'fitness'
                else self.population.random_selection)
        return self._get_args_plain(func, draw)

    def _get_args_plain(self, func, draw):
        """Select the arguments of ``func`` calling ``draw()`` for each one."""
        n_tries = self._number_tries_unique_args
        min_nargs = getattr(func, 'min_nargs', func.nargs)
        if func.unique_args:
            args = {}
            res = []
            for j in range(func.nargs):
                k = draw()
                for _ in range(n_tries):
                    if k not in args:
                        args[k] = 1
                        res.append(k)
                        break
                    else:
                        k = draw()
            if len(res) < min_nargs:
                return None
            return res
        args = []
        for j in range(func.nargs):
            k = draw()
            for _ in range(n_tries):
                if k not in args:
                    break
                else:
                    k = draw()
            args.append(k)
        if len(args) < min_nargs:
            return None
        return args

    def _first_draw(self):
        """Function that draws the reference individual of the heuristics."""
        if self._first_selection == 'fitness':
            return self.population.tournament
        return self.population.random_selection

    def _heuristic_args(self, func, first, choose):
        """Arguments of ``func``: the reference ``first`` and the winners of ``choose()``.

        ``first`` (a position) is the first argument, as the selection paper
        describes; each call of ``choose()`` gives one of the other
        ``func.nargs - 1``. A winner that is already an argument is drawn
        again a few times and then dropped, so the list can be shorter
        than ``func.nargs``; ``None`` if it is shorter than the minimum of
        the function. (Note: up to version 0.18, and in the program that
        produced the results of the article, the reference was not passed to
        the function; version 0.19 corrects it.)
        """
        used = {first: 1}
        res = [first]
        n_tries = self._number_tries_unique_args
        for j in range(func.nargs - 1):
            k = choose()
            for _ in range(n_tries):
                if k not in used:
                    used[k] = 1
                    res.append(k)
                    break
                else:
                    k = choose()
        min_nargs = getattr(func, 'min_nargs', func.nargs)
        if len(res) < min_nargs:
            return None
        return res

    def _selection_mask(self):
        """The mask of the examples the heuristics look at (training part)."""
        return self._mask_ts if self.classifier else self._mask

    def _apply_mask(self, values):
        """``values`` (a list, one array per output) multiplied by the mask.

        The mask is one array, a list with one array per output (regression
        with several outputs) or the number 1 (regression with
        ``tr_fraction`` 1, no validation part), in which case the values are
        returned as they are. The last two cases were added by a review fix
        (fix-2 of #107 and #108) when the regression default became
        ``selection="pearson"``; before, a heuristic in those cases raised.
        """
        m = self._selection_mask()
        if isinstance(m, list):
            return [au.mul(h, mi) for h, mi in zip(values, m)]
        if not isinstance(m, np.ndarray):
            return list(values)
        return [au.mul(h, m) for h in values]

    def _masked_outputs(self, v):
        """The outputs of node ``v`` multiplied by the mask, as a list."""
        hy = v.hy if isinstance(v.hy, list) else [v.hy]
        return self._apply_mask(hy)

    def _get_args_agreement(self, func):
        """Arguments chosen by the smallest agreement with the reference."""
        first = self._first_draw()()
        labels = self.population.population[first].labels(self.classifier)
        return self._heuristic_args(
            func, first, lambda: self._get_args_orthogonal(labels))

    def _cosine_reference(self, first):
        """Masked outputs of the reference ``first`` and their norms."""
        f = self._masked_outputs(self.population.population[first])
        return f, [np.sqrt(np.dot(x, x)) for x in f]

    def _cosine_value(self, reference, x):
        """Sum of the absolute cosines between the outputs of ``x`` and the reference.

        99 if no output has both vectors different from zero.
        """
        f, nf = reference
        value = 0.0
        counter = 0
        for u, fi, nfi in zip(self._masked_outputs(self.population.population[x]),
                              f, nf):
            nu = np.sqrt(np.dot(u, u))
            if nfi != 0 and nu != 0:
                value += abs(np.dot(u, fi) / (nfi * nu))
            else:
                counter += 1
        if counter == len(f):
            return 99.0
        return value

    def _get_args_cosine(self, func):
        """Arguments chosen by the smallest absolute cosine with the reference."""
        first = self._first_draw()()
        reference = self._cosine_reference(first)
        return self._heuristic_args(
            func, first, lambda: self._tournament_min(
                lambda x: self._cosine_value(reference, x)))

    def _tournament_min(self, value):
        """Winner (smallest ``value``) of a tournament among random individuals."""
        vars = self.population.random()
        fit = [(k, value(x)) for k, x in enumerate(vars)]
        return vars[min(fit, key=lambda x: x[1])[0]]

    def _pearson_reference(self, first):
        """Masked outputs of the reference ``first``."""
        return self._masked_outputs(self.population.population[first])

    @staticmethod
    def _mean(u):
        """``u.mean()`` of a one-dimensional array (the same sum and division
        without the overhead of the method)."""
        return np.add.reduce(u) / u.size

    def _pearson_prepare(self, reference):
        """What of the reference the measure needs for each output: ``None``
        if it is zero, else its centred vector and the norm of that."""
        prepared = []
        for v in reference:
            if np.dot(v, v) == 0:
                prepared.append(None)
                continue
            vc = v - self._mean(v)
            prepared.append((vc, np.sqrt(np.dot(vc, vc))))
        return prepared

    def _pearson_prepared_value(self, prepared, x):
        """The measure of ``x`` against a reference that went through
        ``_pearson_prepare`` (which is done once for all the candidates)."""
        value = 0.0
        for u, ref in zip(self._masked_outputs(self.population.population[x]),
                          prepared):
            if np.dot(u, u) == 0 or ref is None:
                value += 99.0
                continue
            uc = u - self._mean(u)
            nu = np.sqrt(np.dot(uc, uc))
            vc, nv = ref
            if nu == 0 or nv == 0:
                value += 99.0
            else:
                value += abs(np.dot(uc, vc) / (nu * nv))
        return value

    def _pearson_value(self, reference, x):
        """Sum of the absolute Pearson correlations between the outputs of ``x`` and the reference.

        An output where one of the vectors is zero or constant adds 99.
        """
        return self._pearson_prepared_value(self._pearson_prepare(reference), x)

    def _get_args_pearson(self, func):
        """Arguments chosen by the smallest absolute Pearson correlation with the reference."""
        first = self._first_draw()()
        prepared = self._pearson_prepare(self._pearson_reference(first))
        return self._heuristic_args(
            func, first, lambda: self._tournament_min(
                lambda x: self._pearson_prepared_value(prepared, x)))

    def _relative_semantics(self, v, target):
        """Target minus the masked outputs of ``v``, one vector per output."""
        return [t - u for t, u in zip(target, self._masked_outputs(v))]

    def _angle_target(self):
        """The masked target, one vector per output."""
        Y = self.y if isinstance(self.y, list) else [self.y]
        return self._apply_mask(Y)

    def _angle_reference(self, first, target):
        """Unit relative semantics of ``first``; ``None`` if some output has a null error."""
        res = []
        for e in self._relative_semantics(self.population.population[first],
                                          target):
            norm = np.sqrt(np.dot(e, e))
            if norm <= 1e-7:
                return None
            res.append(e / norm)
        return res

    def _angle_value(self, reference, x, target):
        """Sum of the angles between the relative semantics of ``x`` and the reference."""
        value = 0.0
        for e, r in zip(self._relative_semantics(self.population.population[x],
                                                 target), reference):
            norm = np.sqrt(np.dot(e, e))
            if norm > 0.0:
                # min and max of the number give what np.clip gives (also
                # for nan) without its overhead
                value += float(np.arccos(min(max(np.dot(e / norm, r), -1.0),
                                             1.0)))
        return value

    def _get_args_angle(self, func):
        """Arguments chosen by Angle-Driven Selection.

        Each one is, among ``_ANGLE_CANDIDATES`` individuals drawn as the
        reference is, the one whose relative semantics (target minus
        output) forms the largest angle with that of the reference. When the
        reference has no error the arguments are chosen at random.
        """
        draw = self._first_draw()
        first = draw()
        target = self._angle_target()
        reference = self._angle_reference(first, target)
        if reference is None:
            return self._get_args_plain(func, self.population.random_selection)

        def choose():
            fit = []
            for _ in range(_ANGLE_CANDIDATES):
                x = draw()
                fit.append((x, self._angle_value(reference, x, target)))
            return max(fit, key=lambda x: x[1])[0]
        return self._heuristic_args(func, first, choose)

    def _novelty_row(self, v):
        """Predicted class of ``v`` on each training example."""
        hy = v.hy if isinstance(v.hy, list) else [v.hy]
        index = self._mask_ts_index
        return np.argmax(np.array([h[index] for h in hy]), axis=0)

    def _novelty_build(self):
        """Create the labels and counts of the current population."""
        pop = self.population.population
        nclasses = len(pop[0].hy)
        if nclasses <= 2 ** 8:
            dtype = np.uint8
        elif nclasses <= 2 ** 16:
            dtype = np.uint16
        else:
            dtype = np.uint32
        n_tr = self._mask_ts_index.shape[0]
        capacity = max(self._popsize, len(pop))
        self._novelty_labels = np.zeros((capacity, n_tr), dtype=dtype)
        self._novelty_counts = np.zeros((n_tr, nclasses), dtype=np.int32)
        self._novelty_arange = np.arange(n_tr)
        self._novelty_n = 0
        for v in pop:
            self._novelty_add(v)

    def _novelty_add(self, v):
        """Account for the individual ``v`` appended to the population."""
        labels = self._novelty_labels
        if self._novelty_n == labels.shape[0]:
            labels = np.concatenate([labels, np.zeros_like(labels)])
            self._novelty_labels = labels
        row = self._novelty_row(v)
        labels[self._novelty_n] = row
        self._novelty_counts[self._novelty_arange, row] += 1
        self._novelty_n += 1

    def _novelty_replace(self, k, v):
        """Account for the individual ``v`` that replaced the one at position ``k``."""
        counts = self._novelty_counts
        ar = self._novelty_arange
        counts[ar, self._novelty_labels[k]] -= 1
        row = self._novelty_row(v)
        self._novelty_labels[k] = row
        counts[ar, row] += 1

    def _novelty_reset(self):
        """Forget the novelty state; it is rebuilt when next needed."""
        self._novelty_labels = None
        self._novelty_counts = None

    def _novelty_value(self, x):
        """Sum over the training examples of the inverse frequency of the label of ``x``.

        The frequency of an example is the fraction of the population that
        predicts, for it, the same class as ``x``; the denominator is always the
        population size.
        """
        counts = self._novelty_counts[self._novelty_arange,
                                      self._novelty_labels[x]]
        p = counts / float(self.population.popsize)
        return float(np.sum(1.0 / (p + 1e-5)))

    def _get_args_novelty(self, func):
        """Arguments chosen by Novelty Search: the most novel of a tournament.

        All ``func.nargs`` arguments are returned (there is no reference).
        """
        if getattr(self, '_novelty_labels', None) is None:
            self._novelty_build()
        args = {}
        res = []
        n_tries = self._number_tries_unique_args

        def choose():
            vars = self.population.random()
            fit = [(k, self._novelty_value(x)) for k, x in enumerate(vars)]
            return vars[max(fit, key=lambda x: x[1])[0]]
        for j in range(func.nargs):
            k = choose()
            for _ in range(n_tries):
                if k not in args:
                    args[k] = 1
                    res.append(k)
                    break
                else:
                    k = choose()
        if len(res) < getattr(func, 'min_nargs', func.nargs):
            return None
        return res

    def random_offspring(self):
        "Returns an offspring with the associated weight(s)"
        function_set = self.function_set
        function_selection = self._function_selection_ins
        function_selection.density = self.population.density
        function_selection.unfeasible_functions.clear()
        for i in range(self._number_tries_feasible_ind):
            if self._function_selection:
                func_index = function_selection.tournament()
            else:
                func_index = function_selection.random_function()
            func = function_set[func_index]
            args = self.get_args(func)
            if args is None:
                continue
            args = [self.population.population[x].position for x in args]
            f = self._random_offspring(func, args)
            if f is None:
                function_selection.unfeasible_functions.add(func_index)
                continue
            function_selection[func_index] = f.fitness
            return f
        raise RuntimeError("Could not find a suitable random offpsring")

    def create_population(self):
        "Create the initial population"
        self.population.create_population()

    def stopping_criteria_tl(self):
        """Whether ``time_limit`` seconds have passed since ``fit`` started."""
        if self._time_limit is not None:
            if time.time() - self._init_time > self._time_limit:
                return True
        return False

    def stopping_criteria(self):
        "Test whether the stopping criteria has been achieved."
        if self.stopping_criteria_tl():
            return True
        if self.generations < np.inf:
            inds = self.popsize * self.generations
            flag = inds <= len(self.population.hist)
        else:
            flag = False
        if flag:
            return True
        est = self.population.estopping
        if self._tr_fraction < 1:
            if est is not None and est.fitness_vs == 0:
                return True
        esr = self._early_stopping_rounds
        if self._tr_fraction < 1 and esr is not None and est is not None:
            position = self.population.estopping.position
            if position < self.init_popsize:
                position = self.init_popsize
            return (len(self.population.hist) +
                    self._unfeasible_counter -
                    position) > esr
        return flag

    def nclasses(self, v):
        "Number of classes of v, also sets the labes"
        if not self.classifier:
            return 0
        if isinstance(v, list):
            self._labels = np.arange(len(v))
            return
        if not isinstance(v, np.ndarray):
            v = tonparray(v)
        self._labels = np.unique(v)
        return self._labels.shape[0]

    def replace(self, a):
        "Replace an individual in the population with individual a"
        self.population.replace(a)

    def shuffle_tr2ts(self):
        """Test set made by shuffling each input of the training set independently.

        It is what ``fit`` uses as test set when ``test_set="shuffle"``.
        """
        L = []
        for x in self.X:
            l = np.array(x.hy)
            np.random.shuffle(l)
            L.append(l)
        return np.array(L).T

    def fit(self, X, y, test_set=None):
        """Run the evolution.

        Parameters
        ----------
        X : array_like
            Inputs, one row per example. A list with one array per input
            (column) is also accepted.
        y : array_like
            In classification the class of each example (numbers); in
            regression the real target. With several outputs a list with
            one array per output.
        test_set : array_like or str, optional
            Inputs to be evaluated along the evolution so that predictions
            of the models are available without evaluating them again;
            ``"shuffle"`` creates one from the training inputs.

        Returns
        -------
        EvoDAG
            The engine itself. Use ``model`` to obtain the fitted model.

        Raises
        ------
        RuntimeError
            If no suitable individual can be found, or if there is no
            validation split and no limit of generations.

        Examples
        --------
        >>> import numpy as np
        >>> from EvoDAG import RGP
        >>> rng = np.random.RandomState(0)
        >>> X = rng.randn(100, 3)
        >>> y = (X[:, 0] > 0).astype(int)
        >>> engine = RGP.init(popsize=50, early_stopping_rounds=50, seed=0)
        >>> engine.fit(X, y) is engine
        True
        >>> len(engine.population.hist) > 0
        True
        """
        self._init_time = time.time()
        self.X = X
        if self._popsize == "nvar":
            self._popsize = self.nvar + len(self._input_functions)
        if isinstance(test_set, str) and test_set == 'shuffle':
            test_set = self.shuffle_tr2ts()
        nclasses = self.nclasses(y)
        if self.classifier and self._multiple_outputs:
            pass
        elif nclasses > 2:
            assert False
            self._multiclass = True
            return self.multiclass(X, y, test_set=test_set)
        self.y = y
        if test_set is not None:
            self.Xtest = test_set
        for _ in range(self._number_tries_feasible_ind):
            self._logger.info("Starting evolution")
            try:
                self.create_population()
                if self.stopping_criteria_tl():
                    break
            except RuntimeError as err:
                self._logger.info("Done evolution (RuntimeError (%s), hist: %s)" % (err, len(self.population.hist)))
                return self
            self._logger.info("Population created (hist: %s)" % len(self.population.hist))
            if len(self.population.hist) >= self._tournament_size:
                break
        if len(self.population.hist) == 0:
            raise RuntimeError("Could not find a suitable individual")
        if len(self.population.hist) < self._tournament_size:
            self._logger.info("Done evolution (hist: %s)" % len(self.population.hist))
            return self
        if self._remove_raw_inputs:
            for x in range(self.nvar):
                self._X[x] = None
        while not self.stopping_criteria():
            try:
                a = self.random_offspring()
            except RuntimeError as err:
                self._logger.info("Done evolution (RuntimeError (%s), hist: %s)" % (err, len(self.population.hist)))
                return self
            self.replace(a)
        self._logger.info("Done evolution (hist: %s)" % len(self.population.hist))
        return self

    def trace(self, n):
        """Positions in the history of the nodes that individual ``n`` depends on, sorted.

        Parameters
        ----------
        n : EvoDAG.node.Variable
            An individual of the history.
        """
        return self.population.trace(n)

    def model(self, v=None):
        """Return the model of node ``v``.

        Parameters
        ----------
        v : EvoDAG.node.Variable, optional
            An individual found in ``population.hist``. By default the
            early stopping individual, the best on the validation split.

        Returns
        -------
        EvoDAG.model.Model
            The nodes needed to predict, with their coefficients.

        Examples
        --------
        >>> import numpy as np
        >>> from EvoDAG import RGP, Model
        >>> rng = np.random.RandomState(0)
        >>> X = rng.randn(100, 3)
        >>> y = (X[:, 0] > 0).astype(int)
        >>> engine = RGP.init(popsize=50, early_stopping_rounds=50, seed=0)
        >>> isinstance(engine.fit(X, y).model(), Model)
        True
        """
        return self.population.model(v=v)

    def decision_function(self, v=None, X=None):
        """Decision function, i.e. the raw outputs of the model.

        Parameters
        ----------
        v : EvoDAG.node.Variable, optional
            Individual whose model is used; the early stopping one by default.
        X : array_like, optional
            Inputs to evaluate. If ``None`` the output on the test set given
            to ``fit`` is returned.

        Returns
        -------
        list or numpy.ndarray
            In classification a list with one array per class.

        Examples
        --------
        >>> import numpy as np
        >>> from EvoDAG import RGP
        >>> rng = np.random.RandomState(0)
        >>> X = rng.randn(100, 3)
        >>> y = (X[:, 0] > 0).astype(int)
        >>> engine = RGP.init(popsize=50, early_stopping_rounds=50, seed=0)
        >>> df = engine.fit(X, y).decision_function(X=X)
        >>> len(df), df[0].shape
        (2, (100,))
        """
        m = self.model(v=v)
        return m.decision_function(X)

    def predict(self, v=None, X=None):
        """Predict ``X``: the classes in classification, the values in regression.

        It can be called as ``predict(X)`` or as ``predict(v, X)``.

        Parameters
        ----------
        v : EvoDAG.node.Variable or array_like, optional
            Individual whose model is used; if ``X`` is not given this is
            taken as the inputs.
        X : array_like, optional
            Inputs to predict.

        Returns
        -------
        numpy.ndarray
            One value per example, in the labels of the training data.

        Examples
        --------
        >>> import numpy as np
        >>> from EvoDAG import RGP
        >>> rng = np.random.RandomState(0)
        >>> X = rng.randn(100, 3)
        >>> y = (X[:, 0] > 0).astype(int)
        >>> engine = RGP.init(popsize=50, early_stopping_rounds=50, seed=0)
        >>> hy = engine.fit(X, y).predict(X)
        >>> sorted(set(hy.tolist())) == [0, 1]
        True
        """
        if X is None:
            X = v
            v = None
        m = self.model(v=v)
        return m.predict(X)

    @classmethod
    def init(cls, params_fname=None, seed=None, classifier=True, **kwargs):
        """Create an engine from a file of parameters.

        Parameters
        ----------
        params_fname : str or dict, optional
            JSON file (also gzip compressed when its name ends in ``.gz``)
            or dictionary with the parameters. A file that contains a list,
            as the one written by ``EvoDAG-params``, uses its first element.
            By default ``EvoDAG/conf/default_parameters.json`` in
            classification and ``default_parameters_r.json`` in regression.
        seed : int, optional
            Overrides the seed of the parameters.
        classifier : bool, optional
            Selects the default parameters when ``params_fname`` is not
            given (default true, classification).
        **kwargs
            Parameters that override those of the file. Keys that are the
            name of a function (``Add``, ``Mul``, ...) switch it on or off
            (boolean) or set its number of arguments (integer, 0 removes it).

        Returns
        -------
        EvoDAG
            An engine that is not fitted.

        Examples
        --------
        >>> from EvoDAG import RGP
        >>> engine = RGP.init(popsize=20, Mul=0, seed=2)
        >>> engine.popsize
        20
        >>> "Mul" in [f.__name__ for f in engine.function_set]
        False
        """
        import os
        from .utils import RandomParameterSearch
        import json
        import gzip
        if params_fname is None:
            if classifier:
                kw = os.path.join(os.path.dirname(__file__),
                                  'conf', 'default_parameters.json')
            else:
                kw = os.path.join(os.path.dirname(__file__),
                                  'conf', 'default_parameters_r.json')
        else:
            kw = params_fname
        if not isinstance(kw, dict):
            if kw.endswith('.gz'):
                func = gzip.open
            else:
                func = open
            with func(kw, 'rb') as fpt:
                try:
                    d = fpt.read()
                    kw = json.loads(str(d, encoding='utf-8'))
                except TypeError:
                    kw = json.loads(d)
            if isinstance(kw, list):
                kw = kw[0]
        if seed is not None:
            kw['seed'] = seed
        kw.update(kwargs)
        kw = RandomParameterSearch.process_params(kw)
        return cls(**kw)


RGP = EvoDAG
RootGP = RGP

#: The function classes that are not in the default ``function_set`` of the
#: engine constructor; a parameter key with their name switches them on.
OPT_IN_FUNCTIONS = [PowMul]


def function_registry():
    """Every function class that a parameter key can name, in order.

    The default ``function_set`` of the engine constructor followed by the
    opt-in classes (``OPT_IN_FUNCTIONS``). ``RandomParameterSearch.process_params``
    and the command line resolve the function keys (``Add``, ``PowMul``, ...)
    with it, and the ``function_set`` they build follows this order.

    Returns
    -------
    list
        The node classes.

    Examples
    --------
    >>> from EvoDAG.base import function_registry
    >>> names = [f.__name__ for f in function_registry()]
    >>> names[:3], names[-1]
    (['Add', 'Mul', 'Div'], 'PowMul')
    """
    # an instance (not the signature) as before: creating it seeds NumPy's
    # global generator, which the callers have always done
    return list(EvoDAG()._function_set) + OPT_IN_FUNCTIONS
