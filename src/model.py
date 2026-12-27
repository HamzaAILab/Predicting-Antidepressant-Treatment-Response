"""Paper pp. 4–6. M1–M4 denote the blueprint's local equation labels."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import KernelPCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from .dataset import BANDS, PANEL


def scale(X, scaler):
    """M1. Suppress constant training columns even for unseen values."""
    a = scaler.transform(X)
    a[:, scaler.data_range_ == 0] = 0
    return a


def select(X, y, cfg, seed):
    """M2. Select within modality, then combine original columns for D and E."""
    scaler = MinMaxScaler().fit(X)
    a = scale(X, scaler)
    masks, ranks, flags = {}, {}, {}
    params = cfg['selection']

    def choose(key, ix):
        tree = ExtraTreesClassifier(n_estimators=params['trees'], random_state=seed,
                                    criterion='gini', max_features='sqrt')
        weights = tree.fit(a[:, ix], y).feature_importances_
        ranks[key] = dict(zip(X.columns[ix], weights))
        keep = weights >= params['thresholds'][key[0]]
        if not keep.any():
            flags[key] = 'top_one' if weights.max() else 'prior'
            keep[weights.argmax()] = True
        masks[key] = ix[keep]

    for letter, mode in [('A', 'source'), ('B', 'scalp')]:
        for band in BANDS:
            choose(letter+'_'+band, np.array([i for i, name in enumerate(X)
                   if name.startswith(mode+'_') and f'_{band}_' in name]))
    choose('C', np.flatnonzero(X.columns.str.startswith(('madrs_', 'age', 'male'))))
    cord = np.flatnonzero(X.columns.str.startswith('cord_'))
    masks['D'] = np.concatenate([*masks.values(), cord])
    choose('E', masks['D'])
    masks['E_fixed'] = X.columns.get_indexer(PANEL)
    if min(masks['E_fixed']) < 0:
        raise ValueError('Missing Table 6 feature')
    return scaler, masks, ranks, flags


def mapping(a, cfg):
    """M3. Fit RBF KPCA on training rows only, retaining positive modes."""
    k = cfg['kpca']
    mapper = KernelPCA(n_components=min(k['components'], a.shape[1], len(a)-1),
                       gamma=k['gamma'] or 1/a.shape[1], kernel='rbf',
                       eigen_solver='dense', remove_zero_eig=True).fit(a)
    return mapper if mapper.eigenvalues_.size else None


def project(mapper, a):
    return mapper.transform(a) if mapper is not None else np.zeros((len(a), 1))


def classifiers(cfg, seed, sweep=False):
    p = cfg['models']
    models = {
        'RF': RandomForestClassifier(**p['RF'], random_state=seed),
        'AdaBoost': AdaBoostClassifier(**p['AdaBoost'], random_state=seed),
        'SVM': CalibratedClassifierCV(SVC(**p['SVM']), method='sigmoid',
                                      cv=cfg['calibration_folds'], ensemble=False),
        'CART': DecisionTreeClassifier(**p['CART'], random_state=seed),
        'MLP': MLPClassifier(**p['MLP'], random_state=seed),
        'GNB': GaussianNB(**p['GNB'])}
    if sweep:
        for size in cfg['tree_sweep']:
            if size != p['RF']['n_estimators']:
                models[f'RF_{size}'] = RandomForestClassifier(
                    **{**p['RF'], 'n_estimators': size}, random_state=seed)
    return models


def fit_models(z, y, cfg, seed, sweep):
    result = classifiers(cfg, seed, sweep)
    for name, estimator in result.items():
        if not np.ptp(z, axis=0).any():
            estimator = DummyClassifier(strategy='prior')
        result[name] = estimator.fit(z, y)
    return result


def scores(model, z):
    """M4. Forest vote share is primary. Retain mean leaf probabilities too."""
    prob = model.predict_proba(z)[:, 1]
    if isinstance(model, RandomForestClassifier):
        return np.mean([t.predict(z) for t in model.estimators_], axis=0), prob
    return prob, prob
