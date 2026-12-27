"""Synthetic analytical base tables, Jaworska et al., pp. 3–4 and Table 6."""
import numpy as np
import pandas as pd

BANDS = ('delta', 'theta', 'alpha1', 'alpha2', 'beta')
PANEL = ('scalp_bl_theta_Fp2 scalp_bl_alpha2_P8 scalp_bl_alpha1_Fp2 '
         'source_bl_alpha1_R_BA25 madrs_w1_06 scalp_w1_theta_P8 '
         'source_w1_alpha1_L_BA21 source_w1_alpha1_L_BA41 scalp_w1_delta_P8 '
         'madrs_change_02 scalp_bl_alpha1_Fp1 source_w1_theta_L_BA41').split()
SITES = 'Fp1 Fp2 P8 T8 CP6 FC2 T7 Fz'.split() + [f'Synthetic{i}' for i in range(20)]
AREAS = [f'{side}_{ba}' for side in 'LR' for ba in
         ['BA25', 'BA21', 'BA41'] + [f'Synthetic{i}' for i in range(39)]]


def response(bl, end):
    """D1. Exact integer comparison includes a 50 percent decrease."""
    return (2 * end <= bl).astype(int)


def allocate(total, rng):
    slots = rng.choice(60, int(total), replace=False)
    return np.bincount(slots // 6, minlength=10)


def generate(cfg):
    """Generate one complete paired cohort without reading any participant files."""
    d = cfg['data']
    rng = np.random.default_rng([cfg['seed'], 1])
    signal = d['signal']
    remaining = dict(zip([1, 0], d['counts']))
    rows = []
    while any(remaining.values()):
        latent = rng.normal()
        bl = int(np.clip(round(rng.normal(*d['baseline'])), 22, 60))
        w1 = int(np.clip(round(d['week1'][0] + d['week1'][1] *
                               (0.8*rng.normal() - signal*latent)), 0, 60))
        end = int(np.clip(round(bl*(0.5 - 0.32*latent + 0.24*rng.normal())), 0, 60))
        label = int(2*end <= bl)
        if remaining[label]:
            rows.append((latent, bl, w1, end))
            remaining[label] -= 1
    rng.shuffle(rows)
    n = len(rows)
    idx = pd.Index([f'SYN{i:03}' for i in range(n)], name='id')
    z, bl, w1, end = np.array(rows).T
    out = pd.DataFrame({'madrs_w12_total': end.astype(int)}, index=idx)
    fields = {'age': np.clip(rng.normal(*d['age'], n).round(), 18, 60).astype(int),
              'male': rng.permutation(np.arange(n) < d['male']).astype(int)}
    for visit, totals in [('bl', bl), ('w1', w1)]:
        items = np.stack([allocate(t, rng) for t in totals])
        for j in range(10):
            fields[f'madrs_{visit}_{j+1:02}'] = items[:, j]
        fields[f'madrs_{visit}_total'] = items.sum(axis=1)
    for key in [f'{j+1:02}' for j in range(10)] + (['total'] if d['total_change'] else []):
        fields['madrs_change_'+key] = fields['madrs_w1_'+key] - fields['madrs_bl_'+key]
    tables = {'clinical': pd.DataFrame(fields, index=idx)}
    subject = rng.normal(size=n)
    for mode, sites in [('source', AREAS), ('scalp', SITES)]:
        values = {}
        site_noise = rng.normal(size=(len(sites), n))
        for band in BANDS:
            common = 0.3*subject + 0.4*rng.normal(size=n)
            for visit in ['bl', 'w1']:
                shared = common + 0.25*rng.normal(size=n)
                for site, local in zip(sites, site_noise):
                    key = f'{mode}_{visit}_{band}_{site}'
                    log_power = shared + 0.35*local + rng.normal(size=n)
                    if key in PANEL:
                        log_power += signal*z
                    values[key] = np.log(np.exp(log_power))
        tables[mode] = pd.DataFrame(values, index=idx)
    cord = {}
    for visit in ['bl', 'w1']:
        pair = rng.normal(size=(2, n)) + 0.2*subject
        if d['average_cordance']:
            cord['cord_'+visit] = pair.mean(axis=0)
        else:
            for site, val in zip(['Fp1', 'Fp2'], pair):
                cord[f'cord_{visit}_{site}'] = val
    tables['cordance'] = pd.DataFrame(cord, index=idx)
    return tables, out


def assemble(tables, out):
    """Align participants by ID and exclude incomplete rows across all ABTs."""
    frames = [tables[k] for k in ('source', 'scalp', 'clinical', 'cordance')] + [out]
    if any(not f.index.is_unique for f in frames):
        raise ValueError('Duplicate participant')
    joined = pd.concat(frames, axis=1, verify_integrity=True).dropna()
    if not np.isfinite(joined.to_numpy()).all():
        raise ValueError('Nonfinite values')
    end = joined.pop('madrs_w12_total')
    if any('w12' in k or k in ('y', 'id', 'reduction_pct') for k in joined):
        raise ValueError('Invalid predictor')
    for visit in ['bl', 'w1']:
        items = joined[[f'madrs_{visit}_{i:02}' for i in range(1, 11)]]
        if not items.sum(axis=1).equals(joined[f'madrs_{visit}_total']):
            raise ValueError('MADRS totals inconsistent')
    return joined, response(joined.madrs_bl_total, end).rename('y'), end
