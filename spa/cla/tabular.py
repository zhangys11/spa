'''
TabNet for tabular and spectroscopic profiling data.

A thin, scikit-learn style layer over ``pytorch-tabnet`` that collects the
pieces the study *TabNet versus Chemometrics in NIR and Raman Spectroscopy*
needed and the base library does not provide:

* :class:`TabNet` -- one estimator for classification and regression, with the
  paper's architecture and training schedule as defaults;
* :class:`TabNetEnsemble` -- multi-seed ensemble with the fixed-K rule, the
  K-curve and the cross-seed consensus of the attention importances;
* :class:`TabNetSearch` -- grouped cross-validated random search over the
  architecture, scored on development data only;
* :func:`pretrain_tabnet` / :class:`TabNetSSL` -- masked-feature self-supervised
  pre-training of the encoder and its transfer into the supervised model;
* :func:`stability_curve` -- mean pairwise Spearman correlation between the
  per-seed attention profiles as a function of the smoothing window;
* :func:`mcnemar_test` and :func:`cluster_bootstrap` -- the two statistical
  comparisons used to position TabNet against the chemometric baselines
  (exact McNemar test on the identical test set, bootstrap over held-out
  populations / near-duplicate clusters).

Installation
------------
TabNet needs PyTorch and pytorch-tabnet, which are not hard dependencies of the
package (they are large and only needed for this module)::

    pip install torch pytorch-tabnet      # or: pip install spa-ds[tabnet]

The imports are lazy, so the rest of ``spa`` keeps working without them.
:func:`is_available` tells whether the backend is importable.

Quick start
-----------
Classification, with early stopping on a validation split::

    from spa.cla.tabular import TabNet

    clf = TabNet(task='clf').fit(X_train, y_train, eval_set=(X_val, y_val))
    y_pred = clf.predict(X_test)               # original labels
    proba = clf.predict_proba(X_test)          # softmax probabilities
    mask_matrix, masks = clf.explain(X_test)   # masks: {step: (n_samples, n_features)}
    imp = clf.feature_importances_             # mean attention importance

Regression (same estimator, ``task='reg'``)::

    reg = TabNet(task='reg').fit(X_train, y_train, eval_set=(X_val, y_val))
    y_hat = reg.predict(X_test)

Ten seeds and the fixed K = 7 ensemble used in the paper::

    from spa.cla.tabular import TabNetEnsemble

    ens = TabNetEnsemble(task='reg', n_seeds=10, k=7)
    ens.fit(X_train, y_train, eval_set=(X_val, y_val))
    ens.predict(X_test)                 # mean of the K=7 runs
    ens.curve(X_test, y_test)           # score as a function of K
    ens.consensus_importance()          # mean +/- SD attention importance

Conventions
-----------
* Inputs are dense 2-D arrays ``(n_samples, n_features)``; spectroscopic
  variables are the columns, so preprocessing (SNV, derivatives, binning) is
  done before the estimator sees the data. Standardisation on the training
  split is the minimum the paper used everywhere.
* Classification labels may be arbitrary, e.g. strings: they are encoded
  internally and decoded again by ``predict``.
* ``seed`` fixes both numpy and torch, and the same seed reproduces the
  paper's runs (the seeds 0-9 are the ten canonical runs).
* ``eval_set`` drives early stopping (``patience``); the validation set never
  enters the gradients otherwise, and the search in :class:`TabNetSearch`
  never sees the test partition.

Troubleshooting
---------------
* ``pip install pytorch-tabnet`` alone is not enough: the backend also needs
  ``torch``. :func:`is_available` says whether both are importable.
* If ``fit`` dies with a segmentation fault and no Python exception, the
  multithreaded BatchNorm of the local torch build is at fault; call
  ``spa.cla.tabular.set_threads(1)`` once and refit. The scripts of the paper
  pin one thread for this reason.
* ``batch_size`` larger than the training set leaves no mini-batch at all
  (the backend drops incomplete batches by default), so ``fit`` raises instead
  of returning an untrained model; lower ``batch_size`` or pass
  ``drop_last=False``.

Citation
--------
If you use the code and its related resources, please cite this work:

TabNet versus chemometrics in NIR and Raman spectroscopy: Robustness and
interpretability. Chemometrics and Intelligent Laboratory Systems, 2026, 279: 105912.
doi: 10.1016/j.chemolab.2026.105912

The architecture itself is described in:

TabNet: Attentive Interpretable Tabular Learning. AAAI 2021.
doi: 10.1609/aaai.v35i8.16826
'''

import time

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split

__all__ = ['DEFAULT_PARAMS', 'DEFAULT_FIT', 'SEARCH_SPACE', 'is_available',
           'set_threads', 'TabNet', 'TabNetEnsemble', 'TabNetSearch', 'TabNetSSL',
           'pretrain_tabnet', 'sample_params',
           'stability_curve', 'mcnemar_test', 'cluster_bootstrap']


# --------------------------------------------------------------------------
# defaults of the published protocol (Table 1 of the paper)
# --------------------------------------------------------------------------
DEFAULT_PARAMS = {
    # width of the decision (n_d) and attention (n_a) steps; n_a = n_d when None
    'n_d': 128, 'n_a': None,
    'n_steps': 3,              # sequential decision steps = number of masks
    'gamma': 1.5,              # coefficient for feature reuse
    'n_independent': 2, 'n_shared': 2,
    'lambda_sparse': 1e-4,     # sparsity regularisation of the masks
    'momentum': 0.02,          # BatchNorm momentum
    'clip_value': 2.0,         # gradient clipping
    'mask_type': 'sparsemax',  # 'sparsemax' or 'entmax'
    'lr': 0.02,                # Adam
    'scheduler_gamma': 0.95,   # StepLR
    'scheduler_step': 20,
}

# training schedule per task (epochs, early-stopping patience, batch sizes)
DEFAULT_FIT = {
    'reg': {'max_epochs': 100, 'patience': 15, 'batch_size': 256, 'virtual_batch_size': 128},
    'clf': {'max_epochs': 100, 'patience': 12, 'batch_size': 128, 'virtual_batch_size': 64},
}

# random-search space of the grouped-CV selection stage (Table S3)
SEARCH_SPACE = {
    'n_d': [16, 32, 64, 128],
    'n_steps': [3, 4, 5],
    'gamma': [1.3, 1.5, 1.8],
    'lambda_sparse': ('log', 1e-5, 1e-2),
    'lr': ('log', 1e-3, 10 ** -1.5),
    'batch_size': [128, 256, 512],
}

_HINT = ('TabNet needs PyTorch and pytorch-tabnet, which are optional dependencies:\n'
         '    pip install torch pytorch-tabnet    (or: pip install spa-ds[tabnet])')


# --------------------------------------------------------------------------
# backend helpers
# --------------------------------------------------------------------------
def _import_tabnet():
    '''Import the backend lazily.

    Returns (torch, TabNetClassifier, TabNetRegressor, TabNetPretrainer).
    '''
    try:
        import torch
        from pytorch_tabnet.pretraining import TabNetPretrainer
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
    except ImportError as exc:      # pragma: no cover - depends on the environment
        raise ImportError(_HINT) from exc
    return torch, TabNetClassifier, TabNetRegressor, TabNetPretrainer


def is_available():
    '''True when torch and pytorch-tabnet can be imported, so that the estimators run.'''
    try:
        _import_tabnet()
        return True
    except ImportError:
        return False


def set_threads(n):
    '''
    Pin the number of torch threads, and return the value actually set.

    The scripts of the paper call ``torch.set_num_threads(1)`` before every run.
    That is also the workaround for a build-dependent crash: on some macOS /
    macOS-Intel combinations of torch and OpenMP the multithreaded BatchNorm
    **segfaults** inside the first forward pass, while a single thread is fine
    (the traceback ends in ``torch.nn.functional.batch_norm``). If
    :meth:`TabNet.fit` dies without a Python exception, call
    ``set_threads(1)`` first.
    '''
    torch, _, _, _ = _import_tabnet()
    torch.set_num_threads(int(n))
    return int(torch.get_num_threads())


def _device_name(device='auto'):
    '''Map the spa device convention (CUDA -> MPS -> CPU) to pytorch-tabnet's
    ``device_name``, which only knows ``'auto'``, ``'cuda'`` and ``'cpu'``
    (MPS is not a TabNet backend, so it falls back to CPU).'''
    if device is None:
        return 'auto'
    try:
        from ..device import resolve_device_str
        name = resolve_device_str(device)
    except Exception:               # spa.device unavailable or torch missing
        name = device if isinstance(device, str) else str(device)
    if str(name).startswith('cuda'):
        return 'cuda'
    if str(name) == 'cpu':
        return 'cpu'
    return 'auto'


def _arch_kwargs(params=None, seed=0, device='auto', verbose=0):
    '''Translate the module's parameter names into pytorch-tabnet keyword arguments.'''
    torch, _, _, _ = _import_tabnet()
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    n_d = int(p['n_d'])
    n_a = n_d if p.get('n_a') is None else int(p['n_a'])
    return dict(
        n_d=n_d, n_a=n_a, n_steps=int(p['n_steps']), gamma=float(p['gamma']),
        n_independent=int(p['n_independent']), n_shared=int(p['n_shared']),
        lambda_sparse=float(p['lambda_sparse']), momentum=float(p['momentum']),
        clip_value=float(p['clip_value']), mask_type=str(p.get('mask_type', 'sparsemax')),
        seed=int(seed), verbose=int(verbose), device_name=_device_name(device),
        optimizer_fn=torch.optim.Adam, optimizer_params={'lr': float(p['lr'])},
        scheduler_params={'gamma': float(p['scheduler_gamma']),
                          'step_size': int(p['scheduler_step'])},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
    )


def _check_task(task):
    if task not in ('clf', 'reg'):
        raise ValueError("task must be 'clf' (classification) or 'reg' (regression), got %r"
                         % (task,))
    return task


def _score(task, y_true, y_pred):
    '''R2 for regression, accuracy for classification.'''
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if _check_task(task) == 'reg':
        return float(r2_score(y_true, y_pred))
    return float(accuracy_score(y_true, y_pred))


def _spearman(a, b):
    '''Spearman rho that works with both the old and the new scipy API.'''
    from scipy.stats import spearmanr
    res = spearmanr(a, b)
    return float(getattr(res, 'statistic', getattr(res, 'correlation', np.nan)))


# --------------------------------------------------------------------------
# TabNet estimator
# --------------------------------------------------------------------------
class TabNet(BaseEstimator):
    '''
    TabNet for classification (``task='clf'``) or regression (``task='reg'``).

    Defaults reproduce the configuration of the paper (*TabNet versus
    Chemometrics in NIR and Raman Spectroscopy*, Table 1): ``n_d = n_a = 128``,
    ``n_steps = 3``, ``gamma = 1.5``, two shared and two independent GLU blocks,
    ``lambda_sparse = 1e-4``, Adam with ``lr = 0.02`` and a StepLR schedule
    (``gamma = 0.95``, ``step_size = 20``); see ``DEFAULT_PARAMS`` and
    ``DEFAULT_FIT``.

    Parameters
    ----------
    task : {'clf', 'reg'}
        Classification or regression. The same class does both.
    n_d, n_a : int
        Width of the decision and attention steps. ``n_a = None`` (default)
        means ``n_a = n_d``, which is what the paper used.
    n_steps : int
        Number of decision steps, i.e. of attention masks per sample. The
        interpretability of the model comes from these masks.
    gamma : float
        Coefficient for feature reuse across steps (larger = more reuse).
    n_independent, n_shared : int
        Number of independent / shared GLU blocks per step.
    lambda_sparse : float
        Sparsity regularisation applied to the masks.
    momentum : float
        BatchNorm momentum.
    clip_value : float
        Gradient clipping value.
    mask_type : {'sparsemax', 'entmax'}
        Sparse attention function.
    seed : int
        Seeds numpy and torch. Seeds 0-9 are the ten canonical runs of the paper.
    lr : float
        Adam learning rate.
    scheduler_gamma, scheduler_step : float, int
        StepLR: ``lr *= scheduler_gamma`` every ``scheduler_step`` epochs.
    max_epochs, patience, batch_size, virtual_batch_size : int or None
        Training schedule. ``None`` (default) takes the published value for the
        task from ``DEFAULT_FIT`` (regression: 100/15/256/128,
        classification: 100/12/128/64).
    device : None, 'auto', 'cpu', 'cuda', 'mps' or a torch.device
        ``None`` / ``'auto'`` follows CUDA -> MPS -> CPU; MPS is not a TabNet
        backend and falls back to CPU.
    verbose : int
        0 is silent, 1 prints the training log of the backend.

    Attributes
    ----------
    model_ : the underlying pytorch-tabnet estimator.
    classes_ : ndarray, classification only. Labels seen during ``fit``.
    n_features_in_ : int
    history_ : dict with the per-epoch train/valid losses.
    best_epoch_ : int, the epoch early stopping kept.
    feature_importances_ : ndarray (n_features,). Mean attention importance over
        the training set, averaged over the decision steps.

    Examples
    --------
    >>> from spa.cla.tabular import TabNet
    >>> clf = TabNet(task='clf', n_d=32, n_steps=3, max_epochs=5)
    >>> clf.fit(X_train, y_train, eval_set=(X_val, y_val))       # doctest: +SKIP
    >>> y_pred = clf.predict(X_test)                             # doctest: +SKIP
    >>> M, masks = clf.explain(X_test)                           # doctest: +SKIP

    Notes
    -----
    The backend trains with a fixed epoch budget and early stopping on
    ``eval_set``; without ``eval_set`` it runs ``max_epochs`` epochs. On
    small spectroscopic data always pass a validation set, otherwise the
    ``patience`` criterion never fires.
    '''

    def __init__(self, task='clf', n_d=DEFAULT_PARAMS['n_d'], n_a=DEFAULT_PARAMS['n_a'],
                 n_steps=DEFAULT_PARAMS['n_steps'], gamma=DEFAULT_PARAMS['gamma'],
                 n_independent=DEFAULT_PARAMS['n_independent'],
                 n_shared=DEFAULT_PARAMS['n_shared'],
                 lambda_sparse=DEFAULT_PARAMS['lambda_sparse'],
                 momentum=DEFAULT_PARAMS['momentum'],
                 clip_value=DEFAULT_PARAMS['clip_value'],
                 mask_type=DEFAULT_PARAMS['mask_type'], seed=0,
                 lr=DEFAULT_PARAMS['lr'],
                 scheduler_gamma=DEFAULT_PARAMS['scheduler_gamma'],
                 scheduler_step=DEFAULT_PARAMS['scheduler_step'],
                 max_epochs=None, patience=None, batch_size=None, virtual_batch_size=None,
                 device='auto', verbose=0):
        self.task = task
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.n_independent = n_independent
        self.n_shared = n_shared
        self.lambda_sparse = lambda_sparse
        self.momentum = momentum
        self.clip_value = clip_value
        self.mask_type = mask_type
        self.seed = seed
        self.lr = lr
        self.scheduler_gamma = scheduler_gamma
        self.scheduler_step = scheduler_step
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.device = device
        self.verbose = verbose

    # ---------------------------------------------------------------- helpers
    @property
    def _estimator_type(self):
        '''Estimator type for the sklearn helpers of older releases.'''
        return 'classifier' if self.task == 'clf' else 'regressor'

    def __sklearn_tags__(self):
        '''Estimator tags of scikit-learn >= 1.6 (drives is_classifier / is_regressor).'''
        tags = super().__sklearn_tags__()
        tags.estimator_type = 'classifier' if self.task == 'clf' else 'regressor'
        return tags

    def _arch_params(self):
        '''The architecture parameters of this estimator, as a plain dict.'''
        return dict(n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps, gamma=self.gamma,
                    n_independent=self.n_independent, n_shared=self.n_shared,
                    lambda_sparse=self.lambda_sparse, momentum=self.momentum,
                    clip_value=self.clip_value, mask_type=self.mask_type, lr=self.lr,
                    scheduler_gamma=self.scheduler_gamma, scheduler_step=self.scheduler_step)

    def _build(self, n_features, n_classes=None):
        _, TabNetClassifier, TabNetRegressor, _ = _import_tabnet()
        kwargs = _arch_kwargs(self._arch_params(), seed=self.seed,
                              device=self.device, verbose=self.verbose)
        kwargs['input_dim'] = int(n_features)
        if n_classes is not None:
            kwargs['output_dim'] = int(n_classes)
        base = TabNetRegressor if self.task == 'reg' else TabNetClassifier
        return base(**kwargs)

    def _resolve_fit_params(self, overrides):
        params = dict(DEFAULT_FIT[self.task])
        for key in ('max_epochs', 'patience', 'batch_size', 'virtual_batch_size'):
            value = getattr(self, key)
            if value is not None:
                params[key] = value
        params.update(overrides or {})
        if 'drop_last' not in params:
            params['drop_last'] = True
        return params

    def _prepare_eval(self, eval_set, eval_name=None):
        if eval_set is None:
            return None, None
        pairs = [eval_set] if isinstance(eval_set, tuple) else list(eval_set)
        prepared = []
        for pair in pairs:
            X_val, y_val = pair
            X_val = np.asarray(X_val, dtype=np.float64)
            if X_val.ndim != 2:
                raise ValueError('validation X must be 2-D, got shape %s' % (X_val.shape,))
            y_val = np.asarray(y_val).ravel()
            if self.task == 'reg':
                y_val = y_val.astype(np.float64).reshape(-1, 1)
            else:
                try:
                    y_val = self._encoder.transform(y_val).astype(np.int64)
                except ValueError as exc:
                    raise ValueError('the validation set contains a label that is not '
                                     'in the training set: %s' % (exc,)) from exc
            prepared.append((X_val, y_val))
        if eval_name is None:
            eval_name = ['val'] if len(prepared) == 1 else \
                ['val_%d' % i for i in range(len(prepared))]
        elif isinstance(eval_name, str):
            eval_name = [eval_name]
        if len(eval_name) != len(prepared):
            raise ValueError('eval_name must have one entry per eval_set pair')
        return prepared, list(eval_name)

    def _check_fitted(self):
        if not hasattr(self, 'model_'):
            raise NotFittedError('%s is not fitted yet: call fit() first'
                                 % type(self).__name__)
        return self

    # ------------------------------------------------------------------- fit
    def fit(self, X, y, eval_set=None, eval_name=None, pretrained=None, **fit_kwargs):
        '''
        Fit the model.

        Parameters
        ----------
        X : array-like (n_samples, n_features)
        y : array-like (n_samples,). Class labels for ``task='clf'``, the target
            for ``task='reg'``.
        eval_set : (X_val, y_val) or list of such pairs, optional
            Validation data for early stopping and for the loss curve. A single
            pair may be given without the list.
        eval_name : str or list of str, optional
            Names of the validation sets, defaults to ``'val'``.
        pretrained : pytorch-tabnet TabNetPretrainer, optional
            Encoder weights from :func:`pretrain_tabnet`, transferred before
            training (the self-supervised protocol of the paper).
        **fit_kwargs
            Passed to the backend ``fit`` (e.g. ``weights``, ``drop_last``,
            ``loss_fn``); they override the schedule defaults.

        Returns
        -------
        self
        '''
        _check_task(self.task)
        torch, _, _, _ = _import_tabnet()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError('X must be a 2-D array (n_samples, n_features), got shape %s'
                             % (X.shape,))
        y = np.asarray(y).ravel()
        if len(y) != len(X):
            raise ValueError('X and y have inconsistent lengths: %d vs %d' % (len(X), len(y)))

        n_classes = None
        if self.task == 'reg':
            self._encoder = None
            self.classes_ = None
            y_fit = y.astype(np.float64).reshape(-1, 1)
        else:
            from sklearn.preprocessing import LabelEncoder
            self._encoder = LabelEncoder().fit(y)
            self.classes_ = self._encoder.classes_
            y_fit = self._encoder.transform(y).astype(np.int64)
            n_classes = len(self.classes_)

        np.random.seed(int(self.seed))
        torch.manual_seed(int(self.seed))
        self.model_ = self._build(X.shape[1], n_classes)
        evals, names = self._prepare_eval(eval_set, eval_name)
        params = self._resolve_fit_params(fit_kwargs)
        if params['drop_last'] and int(params['batch_size']) > len(X):
            raise ValueError(
                'batch_size (%d) is larger than the training set (%d) and drop_last=True '
                'would leave zero mini-batches: lower batch_size or pass drop_last=False'
                % (int(params['batch_size']), len(X)))
        self.model_.fit(X_train=X, y_train=y_fit, eval_set=evals, eval_name=names,
                        from_unsupervised=pretrained, **params)
        self.n_features_in_ = int(X.shape[1])
        history = getattr(self.model_, 'history', None)
        self.history_ = dict(getattr(history, 'history', history) or {})
        self.best_epoch_ = getattr(self.model_, 'best_epoch', None)
        return self

    # -------------------------------------------------------------- predict
    def predict(self, X):
        '''Predict class labels (``task='clf'``) or the target (``task='reg'``).'''
        self._check_fitted()
        out = self.model_.predict(np.asarray(X, dtype=np.float64))
        if self.task == 'reg':
            return np.asarray(out, dtype=np.float64).ravel()
        codes = np.asarray(out).astype(int).ravel()
        return self.classes_[codes]

    def predict_proba(self, X):
        '''Class probabilities (softmax over the classes seen in ``fit``).'''
        self._check_fitted()
        if self.task != 'clf':
            raise AttributeError('predict_proba is only available for task="clf"')
        return np.asarray(self.model_.predict_proba(np.asarray(X, dtype=np.float64)))

    def score(self, X, y):
        '''R2 (regression) or accuracy (classification) on ``(X, y)``.'''
        return _score(self.task, y, self.predict(X))

    # ------------------------------------------------------- interpretation
    def explain(self, X, normalize=False):
        '''
        Attention masks of each decision step.

        Parameters
        ----------
        X : array-like (n_samples, n_features)
        normalize : bool
            Normalise the aggregated mask matrix to sum to one per sample.

        Returns
        -------
        mask_matrix : ndarray (n_samples, n_features)
            Masks added over the decision steps, i.e. the importance of every
            variable for every sample.
        masks : dict {step: ndarray (n_samples, n_features)}
            The mask of every decision step; the sequential selection is what
            makes TabNet interpretable (the paper's Figures 3-4).
        '''
        self._check_fitted()
        return self.model_.explain(np.asarray(X, dtype=np.float64), normalize=normalize)

    @property
    def feature_importances_(self):
        '''Mean attention importance per variable, averaged over the training set.'''
        self._check_fitted()
        return np.asarray(self.model_.feature_importances_, dtype=np.float64)

    # ----------------------------------------------------------- persistence
    def save(self, path):
        '''
        Save the fitted model to ``<path>.zip`` plus a ``<path>.spa.json``
        sidecar with the task and the label mapping (the backend file does not
        store them). ``path`` is given without the ``.zip`` extension.
        '''
        self._check_fitted()
        import json
        import os
        p = os.fspath(path)
        base = p[:-4] if p.lower().endswith('.zip') else p
        saved = self.model_.save_model(path=base)
        sidecar = {'task': self.task, 'n_features_in': self.n_features_in_,
                   'classes': None if self.classes_ is None else
                   [c.item() if hasattr(c, 'item') else c for c in self.classes_]}
        with open(base + '.spa.json', 'w', encoding='utf8') as fh:
            json.dump(sidecar, fh)
        return saved

    @classmethod
    def load(cls, path, task='clf', device='auto', verbose=0):
        '''
        Load a model written by :meth:`save`.

        Parameters
        ----------
        path : str
            The path given to :meth:`save` (with or without ``.zip``).
        task : {'clf', 'reg'}
            Needed only for files without the ``.spa.json`` sidecar.
        device, verbose : as in the constructor.

        Returns
        -------
        TabNet
        '''
        import json
        import os
        _, TabNetClassifier, TabNetRegressor, _ = _import_tabnet()
        p = os.fspath(path)
        if os.path.exists(p):
            model_path = p
        elif os.path.exists(p + '.zip'):
            model_path = p + '.zip'
        else:
            raise FileNotFoundError('no TabNet model at %s or %s.zip' % (p, p))
        base = model_path[:-4] if model_path.endswith('.zip') else model_path
        sidecar = {}
        if os.path.exists(base + '.spa.json'):
            with open(base + '.spa.json', encoding='utf8') as fh:
                sidecar = json.load(fh)
            task = sidecar.get('task', task)
        _check_task(task)
        loaded = (TabNetRegressor if task == 'reg' else TabNetClassifier)(
            device_name=_device_name(device), verbose=int(verbose), seed=0)
        loaded.load_model(model_path)
        obj = cls(task=task, device=device, verbose=verbose,
                  seed=int(getattr(loaded, 'seed', 0) or 0))
        obj.model_ = loaded
        n_features = sidecar.get('n_features_in') or getattr(loaded, 'input_dim', None)
        obj.n_features_in_ = int(n_features) if n_features else None
        classes = sidecar.get('classes')
        obj.classes_ = None if task == 'reg' else np.asarray(classes)
        obj._encoder = None
        return obj


# --------------------------------------------------------------------------
# multi-seed ensemble
# --------------------------------------------------------------------------
class TabNetEnsemble:
    '''
    Multi-seed TabNet ensemble, the measurement convention of the paper.

    ``n_seeds`` independent runs (seeds ``seed0 ... seed0 + n_seeds - 1``) are
    trained on the same split; the ensemble prediction is the mean of their
    probabilities (classification) or predictions (regression). The reported
    ensemble is the first ``k`` runs (``k = 7`` in the paper), and
    :meth:`curve` returns the score of every prefix so that the choice of K is
    auditable instead of tuned on the test set.

    Parameters
    ----------
    task : {'clf', 'reg'}
    n_seeds : int
        Number of independent runs (10 in the paper).
    k : int or None
        Number of runs averaged by ``predict``; ``None`` uses all of them.
    seed0 : int
        First seed; the runs use ``seed0, seed0 + 1, ...``.
    params : dict, optional
        Overrides of ``DEFAULT_PARAMS`` (architecture).
    max_epochs, patience, batch_size, virtual_batch_size, device, verbose
        As in :class:`TabNet`.

    Attributes
    ----------
    models_ : list of TabNet
    k_ : int, the number of runs actually averaged.
    val_scores_ : ndarray, validation score of every run (NaN when ``fit`` got
        no validation set).
    classes_ : ndarray, classification only.

    Examples
    --------
    >>> from spa.cla.tabular import TabNetEnsemble
    >>> ens = TabNetEnsemble(task='reg', n_seeds=10, k=7)       # doctest: +SKIP
    >>> ens.fit(X_train, y_train, eval_set=(X_val, y_val))      # doctest: +SKIP
    >>> y_hat = ens.predict(X_test)                             # doctest: +SKIP
    >>> ens.curve(X_test, y_test)                               # doctest: +SKIP
    '''

    def __init__(self, task='clf', n_seeds=10, k=7, seed0=0, params=None,
                 max_epochs=None, patience=None, batch_size=None, virtual_batch_size=None,
                 device='auto', verbose=0):
        self.task = task
        self.n_seeds = n_seeds
        self.k = k
        self.seed0 = seed0
        self.params = params
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.device = device
        self.verbose = verbose

    def _make(self, seed):
        arch = dict(DEFAULT_PARAMS)
        arch.update(self.params or {})
        for key in ('seed', 'device', 'verbose', 'max_epochs', 'patience',
                    'batch_size', 'virtual_batch_size'):
            arch.pop(key, None)     # controlled by the ensemble, not by params
        return TabNet(task=self.task, seed=seed, device=self.device, verbose=self.verbose,
                      max_epochs=self.max_epochs, patience=self.patience,
                      batch_size=self.batch_size,
                      virtual_batch_size=self.virtual_batch_size, **arch)

    def fit(self, X, y, eval_set=None, val_size=0.15, random_state=42, **fit_kwargs):
        '''
        Train ``n_seeds`` models on the same split.

        Parameters
        ----------
        X, y : array-like
            Training data. Without ``eval_set`` a validation split of
            ``val_size`` is drawn once (stratified for classification) and used
            by every run, so that all seeds see identical data.
        eval_set : (X_val, y_val), optional
            Explicit validation pair; takes precedence over ``val_size``.
        val_size : float
            Fraction held out for early stopping when ``eval_set`` is None.
        random_state : int
            Seed of that internal split.
        **fit_kwargs
            Passed to every :meth:`TabNet.fit`.

        Returns
        -------
        self
        '''
        _check_task(self.task)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).ravel()
        if eval_set is None and val_size:
            strat = y if self.task == 'clf' else None
            try:
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X, y, test_size=float(val_size), random_state=random_state,
                    stratify=strat)
            except ValueError:
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X, y, test_size=float(val_size), random_state=random_state)
            eval_set = (X_val, y_val)
        else:
            X_fit, y_fit = X, y

        models, val_scores = [], []
        for i in range(int(self.n_seeds)):
            model = self._make(int(self.seed0) + i)
            model.fit(X_fit, y_fit, eval_set=eval_set, **fit_kwargs)
            models.append(model)
            if eval_set is not None:
                val_scores.append(model.score(eval_set[0], eval_set[1]))
            else:
                val_scores.append(np.nan)
        self.models_ = models
        self.val_scores_ = np.asarray(val_scores, dtype=np.float64)
        self.k_ = len(models) if self.k is None else max(1, min(int(self.k), len(models)))
        self.classes_ = getattr(models[0], 'classes_', None)
        return self

    def _check_fitted(self):
        if not hasattr(self, 'models_'):
            raise NotFittedError('TabNetEnsemble is not fitted yet: call fit() first')
        return self

    def _aggregate(self, X, k):
        X = np.asarray(X, dtype=np.float64)
        used = self.models_[:int(k)]
        if self.task == 'clf':
            return np.mean([m.predict_proba(X) for m in used], axis=0)
        return np.mean([m.predict(X) for m in used], axis=0)

    def predict_proba(self, X):
        '''Mean class probability over the ``k_`` runs.'''
        self._check_fitted()
        if self.task != 'clf':
            raise AttributeError('predict_proba is only available for task="clf"')
        return self._aggregate(X, self.k_)

    def predict(self, X):
        '''Ensemble prediction: argmax of the mean probability, or the mean target.'''
        self._check_fitted()
        out = self._aggregate(X, self.k_)
        if self.task == 'reg':
            return np.asarray(out, dtype=np.float64).ravel()
        return self.classes_[np.asarray(out).argmax(axis=1)]

    def score(self, X, y):
        '''R2 (regression) or accuracy (classification) of the ensemble.'''
        return _score(self.task, y, self.predict(X))

    def single_scores(self, X, y):
        '''Score of every individual run, in seed order.'''
        self._check_fitted()
        return np.asarray([m.score(X, y) for m in self.models_], dtype=np.float64)

    def curve(self, X, y):
        '''
        Ensemble score as a function of K, for K = 1 ... n_seeds.

        Returns
        -------
        list of dict
            ``{'k': int, 'score': accuracy or R2}`` and, for classification,
            also ``'f1'`` (macro). The first point is the single-model score.
        '''
        self._check_fitted()
        y = np.asarray(y).ravel()
        out = []
        for k in range(1, len(self.models_) + 1):
            if self.task == 'reg':
                out.append({'k': k, 'score': _score('reg', y, self._aggregate(X, k))})
            else:
                pred = self.classes_[np.asarray(self._aggregate(X, k)).argmax(axis=1)]
                out.append({'k': k, 'score': float(accuracy_score(y, pred)),
                            'f1': float(f1_score(y, pred, average='macro'))})
        return out

    def consensus_importance(self):
        '''
        Cross-seed consensus of the attention importances.

        Returns
        -------
        dict
            ``'mean'`` and ``'sd'``: ndarray (n_features,), the average and the
            dispersion of the per-seed ``feature_importances_``; ``'per_seed'``:
            ndarray (n_seeds, n_features). The dispersion is what the paper
            reports to argue that the band-level attribution is stable while
            the point-level one is not.
        '''
        self._check_fitted()
        imp = np.vstack([m.feature_importances_ for m in self.models_])
        sd = imp.std(axis=0, ddof=1) if len(imp) > 1 else np.zeros(imp.shape[1])
        return {'mean': imp.mean(axis=0), 'sd': sd, 'per_seed': imp}

    def stability(self, widths=(1, 5, 11, 25, 51, 101)):
        '''
        Cross-seed stability of the attention profiles, see
        :func:`stability_curve`. Needs at least two seeds.
        '''
        return stability_curve(self.consensus_importance()['per_seed'], widths)


# --------------------------------------------------------------------------
# architecture search
# --------------------------------------------------------------------------
def sample_params(rng, space=None):
    '''
    Draw one architecture from a search space.

    Parameters
    ----------
    rng : numpy.random.Generator
    space : dict, optional
        ``{name: [values] | ('log', low, high)}``; defaults to ``SEARCH_SPACE``.

    Returns
    -------
    dict
        Keyword arguments for :class:`TabNet`.
    '''
    space = SEARCH_SPACE if space is None else space
    out = {}
    for key, spec in space.items():
        if isinstance(spec, tuple) and spec and spec[0] == 'log':
            out[key] = float(10 ** rng.uniform(np.log10(spec[1]), np.log10(spec[2])))
        elif isinstance(spec, tuple) and spec and spec[0] == 'int':
            out[key] = int(rng.integers(spec[1], spec[2] + 1))
        else:
            values = list(spec)
            out[key] = values[int(rng.integers(len(values)))]
    return out


class TabNetSearch:
    '''
    Random search over the TabNet architecture, scored by grouped cross-validation.

    Mirrors the selection stage of the paper: the search runs on the
    development data only, folds are grouped when ``groups`` is given (a
    population of mango spectra, a near-duplicate cluster of Raman spectra) so
    that no test group reaches the search, every trial uses the same seed, and
    each fold trains with a small internal validation split for early stopping.
    The selection metric is the negative RMSE (regression) or the macro-F1
    (classification). Partial batches are kept during the search
    (``drop_last=False``) so that it also runs on a small development set; on
    the paper's data no partial batch was involved.

    Parameters
    ----------
    task : {'clf', 'reg'}
    n_trials : int
        Number of random architectures (10 in the paper).
    folds : int
        Number of cross-validation folds (3 for TabNet in the paper).
    epochs : int
        Epoch budget of every trial (60 in the paper).
    space : dict, optional
        Search space, defaults to ``SEARCH_SPACE``.
    subsample : int or None
        If given, trials run on a random subset of that size (the mango tasks
        used 4,000 spectra out of 10,243 for compute reasons).
    val_size : float
        Internal validation fraction of every fold, for early stopping.
    seed : int
        Seed of the search (draws and folds).
    fit_params : dict, optional
        Extra keyword arguments for :meth:`TabNet.fit` during the trials.
    device, verbose : as in :class:`TabNet`.

    Attributes
    ----------
    trials_ : list of dict
        ``{'params', 'score', 'seconds'}`` per configuration, in trial order.
    best_params_, best_score_ : the selected configuration and its CV score.

    Examples
    --------
    >>> from spa.cla.tabular import TabNetSearch
    >>> search = TabNetSearch(task='reg', n_trials=10, folds=3, epochs=60)
    >>> search.fit(X_dev, y_dev, groups=populations)            # doctest: +SKIP
    >>> best = TabNet(task='reg', **search.best_params_)        # doctest: +SKIP
    '''

    def __init__(self, task='clf', n_trials=10, folds=3, epochs=60, space=None,
                 subsample=None, val_size=0.15, seed=0, fit_params=None,
                 device='auto', verbose=1):
        self.task = task
        self.n_trials = n_trials
        self.folds = folds
        self.epochs = epochs
        self.space = space
        self.subsample = subsample
        self.val_size = val_size
        self.seed = seed
        self.fit_params = fit_params
        self.device = device
        self.verbose = verbose

    def _splits(self, X, y, groups):
        if groups is not None:
            cv = GroupKFold(n_splits=int(self.folds))
            return [(tr, te) for tr, te in cv.split(X, y, groups)]
        if self.task == 'clf':
            cv = StratifiedKFold(n_splits=int(self.folds), shuffle=True,
                                 random_state=int(self.seed))
            return [(tr, te) for tr, te in cv.split(X, y)]
        cv = KFold(n_splits=int(self.folds), shuffle=True, random_state=int(self.seed))
        return [(tr, te) for tr, te in cv.split(X)]

    def _fold_score(self, params, X, y, splits):
        scores = []
        for tr, te in splits:
            X_tr, y_tr = X[tr], y[tr]
            idx = np.arange(len(y_tr))
            strat = y_tr if self.task == 'clf' else None
            try:
                i_fit, i_val = train_test_split(idx, test_size=float(self.val_size),
                                                random_state=0, stratify=strat)
            except ValueError:
                i_fit, i_val = train_test_split(idx, test_size=float(self.val_size),
                                                random_state=0)
            model = TabNet(task=self.task, seed=0, device=self.device, verbose=0, **params)
            fit_params = dict(self.fit_params or {})
            fit_params.setdefault('max_epochs', int(self.epochs))
            fit_params.setdefault('patience', 8)
            fit_params.setdefault('drop_last', False)   # small development sets
            model.fit(X_tr[i_fit], y_tr[i_fit],
                      eval_set=(X_tr[i_val], y_tr[i_val]), **fit_params)
            pred = model.predict(X[te])
            if self.task == 'reg':
                scores.append(-float(np.sqrt(mean_squared_error(y[te], pred))))
            else:
                scores.append(float(f1_score(y[te], pred, average='macro')))
        return float(np.mean(scores))

    def fit(self, X, y, groups=None):
        '''
        Run the search.

        Parameters
        ----------
        X, y : array-like
            Development data only -- never the test partition.
        groups : array-like, optional
            Group label per sample for the cross-validation split.

        Returns
        -------
        self
        '''
        _check_task(self.task)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).ravel()
        if X.ndim != 2:
            raise ValueError('X must be a 2-D array, got shape %s' % (X.shape,))
        groups = None if groups is None else np.asarray(groups).ravel()
        rng = np.random.default_rng(int(self.seed))
        if self.subsample is not None and int(self.subsample) < len(y):
            idx = rng.choice(len(y), int(self.subsample), replace=False)
            X, y = X[idx], y[idx]
            groups = None if groups is None else groups[idx]
        splits = self._splits(X, y, groups)
        trials = []
        for t in range(int(self.n_trials)):
            params = sample_params(rng, self.space)
            start = time.time()
            score = self._fold_score(params, X, y, splits)
            trials.append({'params': params, 'score': score,
                           'seconds': time.time() - start})
            if self.verbose:
                print('  TabNet trial %d/%d %s -> %.4f (%.0fs)'
                      % (t + 1, int(self.n_trials), params, score, trials[-1]['seconds']),
                      flush=True)
        self.trials_ = trials
        best = max(trials, key=lambda d: d['score'])
        self.best_params_ = dict(best['params'])
        self.best_score_ = best['score']
        return self


# --------------------------------------------------------------------------
# self-supervised pre-training
# --------------------------------------------------------------------------
def pretrain_tabnet(X_train, X_val=None, pretraining_ratio=0.8, max_epochs=100, patience=10,
                    batch_size=256, virtual_batch_size=128, seed=0, params=None,
                    device='auto', verbose=0):
    '''
    Masked-feature self-supervised pre-training of the TabNet encoder.

    A random fraction of the input features is hidden and reconstructed; the
    resulting encoder is then transferred into the supervised model, which the
    paper reports as the SSL variant (Section 3.4, Table S7). Pre-training must
    use the training partition only.

    Parameters
    ----------
    X_train : array-like (n_samples, n_features)
        Training spectra, already standardised.
    X_val : array-like, optional
        Validation matrix for early stopping of the pre-training.
    pretraining_ratio : float
        Fraction of the features hidden per sample (0.8 in the paper).
    max_epochs, patience, batch_size, virtual_batch_size : int
        Pre-training schedule; the paper used 100 epochs, patience 10 and the
        same batch size as the supervised model of the task.
    seed : int
    params : dict, optional
        Architecture overrides; defaults to ``DEFAULT_PARAMS``.
    device, verbose : as in :class:`TabNet`.

    Returns
    -------
    pytorch-tabnet TabNetPretrainer
        Ready to be passed as ``pretrained=`` to :meth:`TabNet.fit`, or to
        :class:`TabNetSSL`.

    Examples
    --------
    >>> from spa.cla.tabular import pretrain_tabnet, TabNet
    >>> pre = pretrain_tabnet(X_train, X_val=X_val, seed=0)             # doctest: +SKIP
    >>> clf = TabNet(task='clf').fit(X_train, y_train,
    ...                              eval_set=(X_val, y_val), pretrained=pre)  # doctest: +SKIP
    '''
    torch, _, _, TabNetPretrainer = _import_tabnet()
    kwargs = _arch_kwargs(params, seed=seed, device=device, verbose=verbose)
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError('X_train must be a 2-D array, got shape %s' % (X.shape,))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    pretrainer = TabNetPretrainer(**kwargs)
    val = None if X_val is None else [np.asarray(X_val, dtype=np.float64)]
    pretrainer.fit(X_train=X, eval_set=val,
                   eval_name=['val'] if val is not None else None,
                   pretraining_ratio=float(pretraining_ratio), max_epochs=int(max_epochs),
                   patience=int(patience), batch_size=int(batch_size),
                   virtual_batch_size=int(virtual_batch_size), drop_last=False)
    return pretrainer


class TabNetSSL:
    '''
    Two-stage TabNet: masked-feature pre-training, then supervised fine-tuning.

    The pre-training sees the training spectra (and the validation matrix for
    early stopping) but no labels; the weights are then transferred to the
    supervised model through ``from_unsupervised``.

    Parameters
    ----------
    task : {'clf', 'reg'}
    pretraining_ratio : float
        Fraction of hidden features, 0.8 in the paper.
    pre_epochs, pre_patience : int
        Pre-training schedule (100, 10).
    params : dict, optional
        Architecture overrides, defaults to ``DEFAULT_PARAMS``.
    fit_params : dict, optional
        Extra keyword arguments for the supervised fit.
    seed : int
    device, verbose : as in :class:`TabNet`.

    Attributes
    ----------
    pretrainer_ : the fitted TabNetPretrainer.
    model_ : the fitted :class:`TabNet`.

    Examples
    --------
    >>> from spa.cla.tabular import TabNetSSL
    >>> ssl = TabNetSSL(task='clf', seed=0)                     # doctest: +SKIP
    >>> ssl.fit(X_train, y_train, eval_set=(X_val, y_val))      # doctest: +SKIP
    >>> ssl.predict(X_test)                                     # doctest: +SKIP
    '''

    def __init__(self, task='clf', pretraining_ratio=0.8, pre_epochs=100, pre_patience=10,
                 params=None, fit_params=None, seed=0, device='auto', verbose=0):
        self.task = task
        self.pretraining_ratio = pretraining_ratio
        self.pre_epochs = pre_epochs
        self.pre_patience = pre_patience
        self.params = params
        self.fit_params = fit_params
        self.seed = seed
        self.device = device
        self.verbose = verbose

    def fit(self, X, y, eval_set=None):
        '''
        Pre-train the encoder and fine-tune the supervised model.

        Parameters
        ----------
        X, y : array-like
            Training data.
        eval_set : (X_val, y_val), optional
            Validation pair used for early stopping of both stages.

        Returns
        -------
        self
        '''
        _check_task(self.task)
        X = np.asarray(X, dtype=np.float64)
        X_val = None
        if eval_set is not None:
            pair = eval_set if isinstance(eval_set, tuple) else list(eval_set)[0]
            X_val = np.asarray(pair[0], dtype=np.float64)
        fit_defaults = dict(DEFAULT_FIT[self.task])
        self.pretrainer_ = pretrain_tabnet(
            X, X_val=X_val, pretraining_ratio=self.pretraining_ratio,
            max_epochs=self.pre_epochs, patience=self.pre_patience,
            batch_size=fit_defaults['batch_size'],
            virtual_batch_size=fit_defaults['virtual_batch_size'],
            seed=self.seed, params=self.params, device=self.device, verbose=self.verbose)
        arch = dict(DEFAULT_PARAMS)
        arch.update(self.params or {})
        for key in ('seed', 'device', 'verbose'):
            arch.pop(key, None)     # controlled by the SSL wrapper
        self.model_ = TabNet(task=self.task, seed=self.seed, device=self.device,
                             verbose=self.verbose, **arch)
        self.model_.fit(X, y, eval_set=eval_set, pretrained=self.pretrainer_,
                        **(self.fit_params or {}))
        return self

    def _check_fitted(self):
        if not hasattr(self, 'model_'):
            raise NotFittedError('TabNetSSL is not fitted yet: call fit() first')
        return self

    def predict(self, X):
        '''Predict with the fine-tuned model.'''
        self._check_fitted()
        return self.model_.predict(X)

    def predict_proba(self, X):
        '''Class probabilities of the fine-tuned model.'''
        self._check_fitted()
        return self.model_.predict_proba(X)

    def score(self, X, y):
        '''R2 (regression) or accuracy (classification) of the fine-tuned model.'''
        self._check_fitted()
        return self.model_.score(X, y)

    def explain(self, X, normalize=False):
        '''Attention masks of the fine-tuned model, see :meth:`TabNet.explain`.'''
        self._check_fitted()
        return self.model_.explain(X, normalize=normalize)

    @property
    def feature_importances_(self):
        '''Attention importance of the fine-tuned model.'''
        self._check_fitted()
        return self.model_.feature_importances_

    @property
    def classes_(self):
        '''Labels seen during fit, classification only.'''
        return getattr(self.model_, 'classes_', None)


# --------------------------------------------------------------------------
# interpretation and statistics
# --------------------------------------------------------------------------
def stability_curve(importances, widths=(1, 5, 11, 25, 51, 101)):
    '''
    Cross-seed stability of the attention profiles versus the smoothing window.

    The per-seed importance vectors are aggressive at the point level but agree
    once they are read at the width of a vibrational band; this function
    quantifies that, and it is what Supplementary Figure S5 of the paper plots.

    Parameters
    ----------
    importances : array-like (n_seeds, n_features)
        Per-seed ``feature_importances_``, e.g. from
        :meth:`TabNetEnsemble.consensus_importance` (``'per_seed'``).
    widths : sequence of int
        Smoothing windows in spectral points (1 = no smoothing); the paper
        swept 1, 5, 11, 25, 51 and 101 points.

    Returns
    -------
    list of dict
        ``{'width': int, 'spearman': mean, 'spearman_sd': SD}`` per window,
        where the statistics are taken over the pairwise Spearman correlations
        of the smoothed per-seed profiles (45 pairs for ten seeds).
    '''
    from scipy.ndimage import uniform_filter1d
    imp = np.asarray(importances, dtype=np.float64)
    if imp.ndim != 2:
        raise ValueError('importances must be (n_seeds, n_features), got shape %s'
                         % (imp.shape,))
    out = []
    for width in widths:
        if int(width) == 1:
            smoothed = imp
        else:
            smoothed = np.vstack([uniform_filter1d(imp[i], int(width))
                                  for i in range(imp.shape[0])])
        pairs = [_spearman(smoothed[i], smoothed[j])
                 for i in range(smoothed.shape[0])
                 for j in range(i + 1, smoothed.shape[0])]
        pairs = np.asarray(pairs, dtype=np.float64)
        out.append({'width': int(width), 'spearman': float(pairs.mean()),
                    'spearman_sd': float(pairs.std(ddof=1)) if len(pairs) > 1 else 0.0})
    return out


def mcnemar_test(y_true, y_pred_a, y_pred_b):
    '''
    Exact McNemar test between two classifiers evaluated on the same test set.

    Used in the paper to compare the K = 7 ensemble with every chemometric
    baseline sample by sample.

    Parameters
    ----------
    y_true : array-like
    y_pred_a, y_pred_b : array-like
        Predictions of the two models on the same samples.

    Returns
    -------
    dict
        ``'a_only'``: samples only A gets right; ``'b_only'``: samples only B
        gets right; ``'p'``: exact two-sided p-value of the binomial test on
        the discordant pairs (1.0 when there are none).
    '''
    from scipy.stats import binomtest
    y_true = np.asarray(y_true).ravel()
    ok_a = np.asarray(y_pred_a).ravel() == y_true
    ok_b = np.asarray(y_pred_b).ravel() == y_true
    a_only = int(np.sum(ok_a & ~ok_b))
    b_only = int(np.sum(~ok_a & ok_b))
    n_discordant = a_only + b_only
    p_value = 1.0 if n_discordant == 0 else \
        float(binomtest(min(a_only, b_only), n_discordant, 0.5).pvalue)
    return {'a_only': a_only, 'b_only': b_only, 'p': p_value}


def cluster_bootstrap(y_true, y_pred, groups, task='clf', n_resamples=1000, seed=0,
                      alpha=0.05):
    '''
    Bootstrap confidence interval over held-out groups.

    Resamples whole held-out populations (or near-duplicate clusters) instead
    of samples, so that the interval reflects *which* groups were held out on
    top of the seed variance -- the uncertainty the paper reports next to every
    TabNet score.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
        Predictions, or class probabilities ``(n_samples, n_classes)`` (the
        argmax is taken).
    groups : array-like
        Group of every test sample (population / cluster).
    task : {'clf', 'reg'}
    n_resamples : int
    seed : int
    alpha : float
        Two-sided level, 0.05 for a 95% interval.

    Returns
    -------
    dict
        ``'lo'``, ``'median'``, ``'hi'``, ``'n_groups'``, ``'n_resamples'``.
    '''
    _check_task(task)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred)
    if y_pred.ndim == 2:
        y_pred = y_pred.argmax(axis=1)
    y_pred = y_pred.ravel()
    groups = np.asarray(groups).ravel()
    if len(groups) != len(y_true):
        raise ValueError('groups and y_true have inconsistent lengths')
    unique = np.unique(groups)
    indices = [np.where(groups == g)[0] for g in unique]
    rng = np.random.default_rng(int(seed))
    stats = []
    for _ in range(int(n_resamples)):
        pick = rng.integers(0, len(unique), len(unique))
        rows = np.concatenate([indices[j] for j in pick])
        if task == 'reg':
            stats.append(float(r2_score(y_true[rows], y_pred[rows])))
        else:
            stats.append(float(accuracy_score(y_true[rows], y_pred[rows])))
    lo, median, hi = np.percentile(stats, [100 * alpha / 2, 50, 100 * (1 - alpha / 2)])
    return {'lo': float(lo), 'median': float(median), 'hi': float(hi),
            'n_groups': int(len(unique)), 'n_resamples': int(n_resamples)}
