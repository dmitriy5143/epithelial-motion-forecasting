"""Rebuild five velocity forecasts from the two numerical supplement tables."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np

def read_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read('methods/' + name).decode())))

def predict_one(v, a, parameters, ridge):
    # Work in explicit Cartesian coordinates; the reference implementation uses complex numbers.
    s = math.hypot(*v)
    length = math.hypot(*a)
    if s > 1.e-12:
        e = v/s
    elif length > 1.e-12:
        e = a/length
    else:
        e = np.array([1.,0.])
    n = np.array([-e[1], e[0]])
    bounded_a = a * min(1., parameters['change_norm_limit'] / max(length, 1.e-12))
    memory = v + parameters['memory_weight'] * bounded_a
    index = int(s >= parameters['lower_speed_threshold']) + int(s >= parameters['upper_speed_threshold'])
    group = ('lower', 'middle', 'upper')[index]
    interval_mean = e * parameters[group+'_mean_parallel'] + n * parameters[group+'_mean_transverse']
    p, q = float(a @ e), float(a @ n)
    feature_map = dict(speed=s,change_parallel=p,change_transverse=q,speed_squared=s*s,
                       change_parallel_squared=p*p,change_transverse_squared=q*q,speed_times_change_parallel=s*p,
                       speed_times_change_transverse=s*q,change_parallel_times_change_transverse=p*q)
    increment = np.zeros(2)
    for row in ridge:
        feature = row['regression_term']
        z = 1. if feature == 'intercept' else (feature_map[feature] - float(row['training_mean']))/float(row['training_scale'])
        increment += z * np.array([float(row['coefficient_parallel']), float(row['coefficient_transverse'])])
    forecasts = [v,memory,memory+interval_mean,memory+parameters['speed_correction_weight']*v,v+e*increment[0]+n*increment[1]]
    return np.array(forecasts), index, e
def check(archive_path, source, report_path):
    with ZipFile(archive_path) as archive:
        rows = read_rows(archive, 'velocity_forecast_parameters.csv')
        parameters = {r['quantity']:float(r['parameter_value']) for r in rows}
        ridge = read_rows(archive,'direct_regression_coefficients.csv')
    spec = importlib.util.spec_from_file_location('external_reference',source/'frozen.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    model = json.loads((source/'inputs'/'scalar.json').read_bytes())
    controls = json.loads((source/'inputs'/'controls.json').read_bytes())
    rng=np.random.default_rng(20261128)
    v=list(rng.normal(size=(256,2))*[.25,.5])
    a=list(rng.normal(size=(256,2))*[.75,1.1])
    edge_values=[(0.,0.),(0.,1.),(1.e-12,1.e-12),(0.,-4.),(1.e-13,0.)]
    for val in parameters['lower_speed_threshold'], parameters['upper_speed_threshold']:
        for x in (np.nextafter(val,0.),val,np.nextafter(val,math.inf)):
            edge_values.extend([(x,0.),(-x,0.)])
    for vec in edge_values:
        for delta in [(0.,0.),(1.,0.),(0.,-1.),(1.e-14,0.),(0.,parameters['change_norm_limit']),(-3.,2.)]:
            v.append(vec)
            a.append(delta)
    for k in (np.nextafter(parameters['change_norm_limit'],0.),np.nextafter(parameters['change_norm_limit'],math.inf)):
        v.append([.04,0.]); a.append([k,0.])
    v, a = np.asarray(v), np.asarray(a)
    expected,expected_bins,expected_axes,_=frozen.external_predictions(v[:,0]+1j*v[:,1],a[:,0]+1j*a[:,1],model,controls)
    actual_results = [predict_one(vel,delta,parameters,ridge) for vel,delta in zip(v,a,strict=True)]
    actual = np.stack([result[0] for result in actual_results])
    actual_axes = np.stack([result[2] for result in actual_results])
    actual_bins = np.array([result[1] for result in actual_results])
    truth = np.stack((expected.real,expected.imag),axis=-1)
    np.testing.assert_allclose(actual,truth,rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(actual_axes,np.stack((expected_axes.real,expected_axes.imag),axis=-1),rtol=1.e-12,atol=1.e-12)
    np.testing.assert_array_equal(actual_bins,expected_bins)
    report = dict(tested_velocity_pairs=len(actual),models=len(frozen.MODELS),max_absolute_component_errors=dict(
        zip(frozen.MODELS,np.abs(actual-truth).max(axis=(0,2)).tolist(),strict=True)),speed_bins_match=True,
        archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest())
    print(json.dumps(report,indent=2))
    if report_path is not None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional output file for the numerical comparison")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    check(folder / "S1_Data.zip", folder.parent / "transfer" / "pipeline", args.report)
