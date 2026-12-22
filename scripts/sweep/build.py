#!/usr/bin/env python3
"""Rebuild data/ for index.html from experiments/results, the run configs and the EuRoC ground truth.

usage: build.py [--force] [--no-img]
  data/summary.js   window.SWEEP = {v, e, w, c}: per-run metrics and error-over-time
  data/runs/*.js    per-run inspector data (gzip + base64)
  data/img/*/c*.js  rectified left images of every keyframe an inspected run used, 600 frames per chunk
  RESULTS.md        the page's tables as text; findings are copied from index.html
Run files are rebuilt only when missing or older than the run's map.csv, unless --force.
To add an arm, add it to V_ARMS, W_ARMS or C_ARMS below.
"""
import argparse, base64, csv, glob, gzip, json, os, re, sys
import cv2, numpy as np, yaml
from scipy.spatial import cKDTree

X = '/home/felipe-inostroza/code/jvs_slam/experiments'
R = f'{X}/results'
E = '/run/media/felipe-inostroza/KINGSTON/euroc_dataset'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
SEQ = {'V201': 'V2_01_easy', 'V202': 'V2_02_medium', 'V203': 'V2_03_difficult'}

# daExtraKeyposes sweep: (twins, prefix) x N
V_ARMS = [(tw, pre, N) for tw, pre in [('on', ''), ('off', 'nt')] for N in [0, 3, 5, 20, 100, 2000]]
# descriptor weight sweep (twins off, N = all): arm suffix -> family
W_ARMS = {'cal': 'cal', **{f'dw{x}': 'k150' for x in ['0059', '012', '025', '05', '1']},
          **{f'dw{x}t75': 't75' for x in ['0059', '012', '025', '05', '1']}, **{f'dw{x}t100': 't100' for x in ['0059', '012', '025', '05', '1', '2']}}
# calibrated-set variants (twins off, N = all)
C_ARMS = ['calnh', 'calpx08s107', 'calpx08s107nh', 'calpx1s11', 'calpx1s11nh', 'calmh20']


def vrun(q, pre, N): return f'full300_{q}_ks15np10{pre}{"" if N == 0 else f"dx{N}"}_s1'
def wrun(q, arm): return f'full300_{q}_ks15np10ntdx2000{arm}_s1'


def done(n):
    t = f'{X}/{n}.time'
    return os.path.exists(t) and len(open(t).read().split()) >= 4 and os.path.exists(f'{R}/{n}/map.csv')


_gt = {}
def gt(q):
    if q not in _gt:
        g = np.loadtxt(f'{E}/{SEQ[q]}/mav0/state_groundtruth_estimate0/data.csv', delimiter=',', comments='#')[:, :4]
        g[:, 0] *= 1e-9
        _gt[q] = (g, sum(1 for _ in open(f'{E}/EuRoC_TimeStamps/{q}.txt')))
    return _gt[q]


def align(n, q):
    """best trajectory aligned to ground truth like the ATE: (times, aligned est, gt, err mm, aligner, n poses)"""
    est = np.loadtxt(max(glob.glob(f'{R}/{n}/best__*.tum'), key=lambda f: int(re.search(r'best__(\d+)', f).group(1))), ndmin=2)
    g = gt(q)[0]
    i = np.searchsorted(g[:, 0], est[:, 0]).clip(1, len(g) - 1)
    i = np.where(np.abs(g[i - 1, 0] - est[:, 0]) < np.abs(g[i, 0] - est[:, 0]), i - 1, i)
    ok = np.abs(g[i, 0] - est[:, 0]) < 0.02
    P, Q, T = est[ok, 1:4], g[i[ok], 1:4], est[ok, 0]
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
    Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    al = lambda Y: (Rm @ (np.atleast_2d(Y) - mp).T).T + mq
    A = al(P)
    return T, A, Q, np.linalg.norm(A - Q, axis=1) * 1e3, al, est


# trace.csv of this run was truncated by the keypoint-video tool; coverage from the published report
COVER_OVERRIDE = {'full300_V203_ks15np10ntdx2000_s1': 1008}


def metrics(n, q):
    tm = open(f'{X}/{n}.time').read().split()
    tr = [r for r in csv.reader(open(f'{R}/{n}/trace.csv')) if r and r[0].isdigit()]
    m = list(csv.DictReader(open(f'{R}/{n}/map.csv')))
    na = sum(int(r['lm']) >= 0 for r in csv.DictReader(open(f'{R}/{n}/measurements.csv')))
    mg = list(csv.reader(open(f'{R}/{n}/merge_split.csv')))[-1] if os.path.exists(f'{R}/{n}/merge_split.csv') else ['0'] * 4
    T, A, Q, err, _, est = align(n, q)
    fc, nframes = COVER_OVERRIDE[n] if n in COVER_OVERRIDE else int(tr[-1][8]) + 1, gt(q)[1]
    ate = round(float(np.sqrt((err ** 2).mean())), 1) if len(est) > 10 else None
    status = 'start' if len(est) <= 10 else 'collapsed' if na == 0 else 'ok' if fc >= 0.99 * nframes else 'stalled'
    r = dict(sequence=q, run=n, status=status, ate_mm=ate, frames_covered=fc, frames_total=nframes, runtime_s=round(float(tm[0])),
             peak_mem_gb=round(int(tm[3]) / 1e6, 1), landmarks=len(m), assoc_meas=na, merges=int(mg[1]), splits=int(mg[2]),
             twin_merges=int(mg[3]), insp=status in ('ok', 'stalled'))
    if len(mg) > 5:
        r.update(mhTried=int(mg[4]), mhAcc=int(mg[5]))
    return r, (T, err)


def dup_pairs(n, dist=0.10, bits=60):
    m = list(csv.DictReader(open(f'{R}/{n}/map.csv')))
    P = np.array([[float(r[c]) for c in 'xyz'] for r in m])
    D = np.array([np.frombuffer(bytes.fromhex(r['desc']), np.uint8) for r in m])
    return sum(1 for a, b in cKDTree(P).query_pairs(dist) if np.unpackbits(D[a] ^ D[b]).sum() <= bits)


def cfg_terms(n):
    c = yaml.safe_load(open(f'{X}/{n}.yaml'))
    return c, dict(w=c['descriptorLogWeight'], kappa=c['logKappa'], exist=c['logExistenceOdds'], slw=c.get('scaleLogWeight', 20), pd=c['PD'])


def variant_label(c):
    """what a calibrated-set variant changes"""
    info = c['stereoInfo']['data'][0] if isinstance(c.get('stereoInfo'), dict) else 1
    oct_, parts = c.get('stereoSigmaOctaveScale', 1), []
    if info != 1 or oct_ != 1:
        parts.append(f'σ {1 / np.sqrt(info):.2g} px, ×{oct_:g} per octave')
    if c.get('stereoHuberK', 4) <= 0:
        parts.append('no Huber')
    if c.get('mergeMHTries', 0):
        parts.append(f'mergeMH ({c["mergeMHTries"]} tries, {c.get("mergeMHRadius", 0.1) * 100:g} cm, {c.get("mergeMHMaxBits", 60)} bits)')
    return ', '.join(parts) or 'calibrated set'


def run_data(n, q):
    """inspector data of one run's final best hypothesis"""
    T, A, Q, err, al, est = align(n, q)
    m = list(csv.DictReader(open(f'{R}/{n}/map.csv')))
    L = al(np.array([[float(r[c]) for c in 'xyz'] for r in m]))
    lid = {int(r['lm']): i for i, r in enumerate(m)}
    p = {int(r['k']): (float(r['cx']), float(r['cy']), float(r['cz'])) for r in csv.DictReader(open(f'{R}/{n}/poses.csv'))}
    mrows = [r for r in csv.DictReader(open(f'{R}/{n}/measurements.csv')) if int(r['lm']) in lid and int(r['k']) in p]
    ms = [(int(r['k']), lid[int(r['lm'])]) for r in mrows]
    want = {(r['k'], r['nz']) for r in mrows}
    desc = {(r['k'], r['nz']): (r['descL'], r['descR']) for r in csv.DictReader(open(f'{R}/{n}/frames.csv')) if (r['k'], r['nz']) in want}
    ks = sorted({k for k, _ in ms})
    kid = {k: i for i, k in enumerate(ks)}
    C = al(np.array([p[k] for k in ks])) if ks else np.zeros((0, 3))
    r4 = lambda a: [round(float(v), 4) for v in a]
    D = dict(t=r4(T - est[0, 0]), ex=r4(A[:, 0]), ey=r4(A[:, 1]), ez=r4(A[:, 2]), gx=r4(Q[:, 0]), gy=r4(Q[:, 1]), gz=r4(Q[:, 2]),
             err=r4(err), rmse=float(np.sqrt((err ** 2).mean())), median=float(np.median(err)), max=float(err.max()), n=len(err),
             lx=r4(L[:, 0]), ly=r4(L[:, 1]), lz=r4(L[:, 2]), ln=[int(r['numDet']) for r in m],
             cx=r4(C[:, 0]), cy=r4(C[:, 1]), cz=r4(C[:, 2]), kf=ks, mk=[kid[k] for k, _ in ms], ml=[l for _, l in ms], nframes=len(est),
             du=[round(float(r['uL']), 1) for r in mrows], dr=[round(float(r['uR']), 1) for r in mrows], dv=[round(float(r['v']), 1) for r in mrows],
             de=[round(float(r['errPx']), 2) for r in mrows], do=[int(r['octave']) for r in mrows],
             dd=[desc[(r['k'], r['nz'])][0] for r in mrows], dd2=[desc[(r['k'], r['nz'])][1] for r in mrows],
             lid=[int(r['lm']) for r in m], ld=[r['desc'] for r in m], lmin=[round(float(r['minD']), 2) for r in m], lmax=[round(float(r['maxD']), 2) for r in m],
             lb=[int(r['birthK']) for r in m], imgW=752, imgH=480, scaleF=1.2, seq=q, run=n)
    cfg = yaml.safe_load(open(f'{X}/{n}.yaml'))
    ksk, npo, dx = cfg.get('keypose_skip', 1), cfg['numPosesToOptimize'], cfg.get('daExtraKeyposes', 0)
    D['mergeLM'] = bool(cfg.get('mergeLM'))
    if cfg.get('mergeTwinMaxBits'):
        D['twin'] = dict(bits=cfg['mergeTwinMaxBits'], px=3, prob=cfg.get('mergeTwinProb', 1), win=2 * npo + dx * ksk)
    rng = []
    for a in 'xyz':
        lo, hi = np.percentile(D['l' + a], [0.5, 99.5])
        rng.append([round(float(min(lo, min(D['g' + a]))) - 0.3, 2), round(float(max(hi, max(D['g' + a]))) + 0.3, 2)])
    s = [r[1] - r[0] for r in rng]
    D['rng'] = rng
    D['asp'] = dict(zip('xyz', [round(v / max(s), 3) for v in s]))
    return D


def rect_maps(cfg_path):
    """left-camera rectification maps, as loadEuroc builds them"""
    cams = yaml.safe_load(open(cfg_path))['camera_params']
    f32 = lambda v: float(np.float32(v))
    K = [np.array([[f32(c['fx']), 0, f32(c['cx'])], [0, f32(c['fy']), f32(c['cy'])], [0, 0, 1]]) for c in cams]
    Dc = [np.array([c['k1'], c['k2'], c['p1'], c['p2']], float) for c in cams]
    Ti = np.linalg.inv(np.array(cams[1]['cv_c0_to_camera']['data'], float).reshape(4, 4))
    size = (cams[0]['width'], cams[0]['height'])
    R1, _, P1, _, _, _, _ = cv2.stereoRectify(K[0], Dc[0], K[1], Dc[1], size, Ti[:3, :3], Ti[:3, 3], flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1, newImageSize=size)
    return cv2.initUndistortRectifyMap(K[0], Dc[0], R1, P1[:3, :3], size, cv2.CV_32FC1)


def write_js(path, key, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(f'window.__load({json.dumps(key)},{payload});\n')


def write_results(S):
    """RESULTS.md: the page's tables as text, with the findings taken from index.html"""
    import datetime, html
    page = open(os.path.join(os.path.dirname(OUT), 'index.html')).read()

    def findings(sec):
        body = re.search(rf'<section id="{sec}".*?<ul class="findings"[^>]*>(.*?)</ul>', page, re.S).group(1)
        return [html.unescape(re.sub(r'<[^>]+>', '', li)).strip() for li in re.findall(r'<li>(.*?)</li>', body, re.S)]

    f1 = lambda x: '—' if x is None else f'{x:.1f}'
    sg = lambda x: f'{x:+.1f}'.replace('-', '−')
    pct = lambda r: f'{r["frames_covered"] / r["frames_total"] * 100:.1f}%'
    ok = lambda r: r['status'] in ('ok', 'stalled')
    STL = dict(ok='full', stalled='stalled', collapsed='collapsed', start='stuck at start')

    def table(H, rows):
        return '\n'.join(['| ' + ' | '.join(H) + ' |', '|' + '|'.join('---' for _ in H) + '|'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])

    o = [f'# EuRoC parameter sweeps\n\nGenerated by `build.py` on {datetime.date.today()} from `experiments/results`. The interactive version with plots and the landmark inspector is `index.html`. '
         'All runs are single seed. ATE: RMSE in mm after a rigid alignment, over the frames the run covered. Cover: frames up to the last associated measurement, as a share of the sequence.\n']
    o.append('## daExtraKeyposes\n\nN keyposes before the window stay open to Gibbs, merge and split; N = all is `daExtraKeyposes: 2000`. Twin merging on and off.\n')
    o += [f'- {x}' for x in findings('dx')]
    rows = []
    for q in SEQ:
        for tw in ['on', 'off']:
            rs = [r for r in S['v'] if r['sequence'] == q and r['twins'] == tw]
            b = next(r for r in rs if r['N'] == 0)
            rows += [[q, tw, 'all' if r['N'] == 2000 else r['N'], f1(r['ate_mm']), '—' if r['N'] == 0 else sg(r['ate_mm'] - b['ate_mm']), pct(r), f'{r["runtime_s"]} s',
                      r['landmarks'], r['assoc_meas'], r['merges'], r['splits'], r['twin_merges']] for r in rs]
    o += ['', table(['Seq', 'Twins', 'N', 'ATE', 'Δ ATE', 'Cover', 'Runtime', 'Landmarks', 'Associated', 'Merges', 'Splits', 'Twin merges'], rows), '']
    o.append('## Descriptor weight (twin merging off, N = all)\n\nBaseline: −2 per bit with κ = existence = −150 (the N = all, twins-off run above). The 75- and 100-bit sets also scale scaleLogWeight, κ and existence with the weight.\n')
    o += [f'- {x}' for x in findings('dw')]
    FAM = dict(cal='calibrated', k150='κ = −150', t75='75-bit threshold', t100='100-bit threshold')
    rows = []
    for q in SEQ:
        b = next(r for r in S['v'] if r['sequence'] == q and r['twins'] == 'off' and r['N'] == 2000)
        rows.append([q, 'baseline', '−2', '−150', 20, 'full' if b['frames_covered'] >= 0.99 * b['frames_total'] else 'stalled', f1(b['ate_mm']), '—', pct(b), b['landmarks'], b['assoc_meas'], f'{b["runtime_s"]} s'])
        order = list(FAM)
        for r in sorted([r for r in S['w'] if r['sequence'] == q], key=lambda r: (order.index(r['fam']), r['w'])):
            k = f'{r["kappa"]:g}' if r['kappa'] == r['exist'] else f'{r["kappa"]:g} / {r["exist"]:g}'
            rows.append(['', FAM[r['fam']], f'{r["w"]:g}'.replace('-', '−'), k.replace('-', '−'), f'{r["slw"]:g}', STL[r['status']], f1(r['ate_mm']) if ok(r) else '—',
                         sg(r['ate_mm'] - b['ate_mm']) if ok(r) else '—', pct(r), r['landmarks'], r['assoc_meas'], f'{r["runtime_s"]} s'])
    o += ['', table(['Seq', 'Set', 'Per bit', 'κ (/ existence)', 'scaleLogWeight', 'Status', 'ATE', 'Δ ATE', 'Cover', 'Landmarks', 'Associated', 'Runtime'], rows), '']
    o.append('## Calibrated-set variants (twin merging off, N = all)\n\nCalibrated set: PD 0.2, κ −24, existence −3.4, −0.059 per bit, scaleLogWeight 1, σ 1 px, Huber 4. Duplicate pairs: final-map landmark pairs within 10 cm and ≤ 60 bits.\n')
    o += [f'- {x}' for x in findings('cv')]
    rows = []
    for q in SEQ:
        rs = sorted([r for r in S['c'] if r['sequence'] == q], key=lambda r: r['arm'] != 'cal')
        b = rs[0]
        rows += [[q if i == 0 else '', r['label'], STL[r['status']], f1(r['ate_mm']) if ok(r) else '—', '—' if r['arm'] == 'cal' or not ok(r) else sg(r['ate_mm'] - b['ate_mm']), pct(r),
                  r['landmarks'], r['assoc_meas'], r['dup'], f'{r["mhAcc"]} / {r["mhTried"]}' if r.get('mhTried') else '—', f'{r["runtime_s"]} s'] for i, r in enumerate(rs)]
    o += ['', table(['Seq', 'Variant', 'Status', 'ATE', 'Δ ATE', 'Cover', 'Landmarks', 'Associated', 'Dup. pairs', 'mergeMH acc. / tried', 'Runtime'], rows), '']
    open(os.path.join(os.path.dirname(OUT), 'RESULTS.md'), 'w').write('\n'.join(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-img', action='store_true')
    a = ap.parse_args()
    if not os.path.isdir(E):
        sys.exit(f'ground truth not found: {E} (mount the KINGSTON drive)')
    S = dict(v=[], e={}, w=[], c=[])
    insp = []
    for q in SEQ:
        for tw, pre, N in V_ARMS:
            n = vrun(q, pre, N)
            if not done(n):
                continue
            r, (T, err) = metrics(n, q)
            S['v'].append(dict(r, twins=tw, N=N))
            S['e'].setdefault(q, {}).setdefault(tw, {})[N] = dict(t=[round(float(t), 2) for t in (T - T[0])[::4]], e=[round(float(x), 2) for x in err[::4]])
            insp.append((n, q))
        for arm, fam in W_ARMS.items():
            n = wrun(q, arm)
            if not done(n):
                continue
            r, _ = metrics(n, q)
            S['w'].append(dict(r, fam=fam, **cfg_terms(n)[1]))
            if r['insp']:
                insp.append((n, q))
        for arm in C_ARMS + ['cal']:
            n = wrun(q, arm)
            if not done(n):
                continue
            c, terms = cfg_terms(n)
            r, _ = metrics(n, q)
            S['c'].append(dict(r, arm=arm, label='calibrated set' if arm == 'cal' else variant_label(c), dup=dup_pairs(n), **terms))
            if r['insp'] and arm != 'cal':
                insp.append((n, q))
        print(q, 'summary done', flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/summary.js', 'w') as f:
        f.write('window.SWEEP = ' + json.dumps(S, separators=(',', ':')) + ';\n')
    write_results(S)
    kfs = {q: set() for q in SEQ}
    for n, q in insp:
        path = f'{OUT}/runs/{n}.js'
        if a.force or not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(f'{R}/{n}/map.csv'):
            D = run_data(n, q)
            write_js(path, f'runs/{n}', json.dumps(base64.b64encode(gzip.compress(json.dumps(D, separators=(',', ':')).encode(), 9)).decode()))
            print(n, f'{os.path.getsize(path) / 1e6:.2f} MB', flush=True)
        kfs[q].update(int(r['k']) for r in csv.DictReader(open(f'{R}/{n}/measurements.csv')) if int(r['lm']) >= 0)
    if a.no_img:
        return
    for q, ks in kfs.items():
        man = f'{OUT}/img/{q}/frames.json'
        if not a.force and os.path.exists(man) and set(json.load(open(man))) == ks:
            continue
        m0 = rect_maps(f'{X}/{vrun(q, "", 0)}.yaml')
        ts = [l.strip() for l in open(f'{E}/EuRoC_TimeStamps/{q}.txt')]
        ch = {}
        for k in sorted(ks):
            # loadEuroc skips the first timestamp line
            im = cv2.remap(cv2.imread(f'{E}/{SEQ[q]}/mav0/cam0/data/{ts[k + 1]}.png', 0), m0[0], m0[1], cv2.INTER_LINEAR)
            ch.setdefault(k // 600, {})[str(k)] = 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
        for old in glob.glob(f'{OUT}/img/{q}/c*.js'):
            os.remove(old)
        for c, d in ch.items():
            write_js(f'{OUT}/img/{q}/c{c}.js', f'img/{q}/c{c}', json.dumps(d, separators=(',', ':')))
        json.dump(sorted(ks), open(man, 'w'))
        print(q, len(ks), 'frames', flush=True)


if __name__ == '__main__':
    main()
