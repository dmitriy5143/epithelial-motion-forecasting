"""Verify held targets and eligibility cannot change issue-time network output.

Run with fixed initialization for a fast code-path check, or add --refit for a
fresh validation-selected fit. Validation labels may affect model selection.
The check changes labels only after fitting, with all weights held fixed.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import baseline
import edge_inputs


@torch.no_grad()
def check(payload, models, seed):
    graphs = payload['graphs']
    train = graphs['train']
    targets = train.y_px.numpy()[train.target_valid.numpy()]
    median = max(float(np.median(np.linalg.norm(targets, axis=1))), 1.)
    temporal, flow, proposal = models

    def issue(graph, offset):
        enc = baseline.encode_all(temporal, flow, graph)
        preds = baseline.predictions(proposal, graph, enc, payload['norm'])
        features = baseline.issue_features(graph, preds, payload['norm'],
                                           payload['denominator'], median, seed + offset)
        return (*preds, features)

    checks = {}
    for split, offset in (('val', 301), ('test', 401)):
        g = graphs[split]
        ref = issue(g, offset)
        if not all(np.isfinite(v).all() for v in ref):
            raise ValueError(f'Nonfinite reference for {split}.')
        # Perturb the two channels separately. Do not select eligible rows
        # until after prediction, because the eligibility interventions must
        # be compared on exactly the same set of currently visible nodes.
        interventions = {
            'future_displacement': replace(g, y_px=torch.full_like(g.y_px, 1.e5),
                                           y_norm=torch.full_like(g.y_norm, -1.e5)),
            'future_eligibility': replace(g, target_valid=~g.target_valid),
        }
        for name, altered in interventions.items():
            for a, b in zip(ref, issue(altered, offset), strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f'{split}: {name} changed issuance')
        # Positive control to ensure that the forecasting path actually ran.
        history = g.history.clone()
        history[g.history_valid, -1, 0] += 1.
        changed = replace(g, history=history)
        encoded = baseline.encode_all(temporal, flow, changed)
        pred = baseline.predictions(proposal, changed, encoded, payload['norm'])[2]
        changed_rows = int(np.any(pred != ref[2], axis=1).sum())
        if not changed_rows or not np.isfinite(pred).all():
            raise ValueError(f'Positive control failed for {split}.')
        checks[split] = dict(current_rows=len(g.history), eligible_rows=int(g.target_valid.sum()),
                             identical_prediction_and_61_features=list(interventions),
                             current_history_control_changed_predictions=changed_rows)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='MDCK_Edge_XMLs.zip')
    parser.add_argument('--seed', type=int, choices=(7, 42, 123), default=7)
    parser.add_argument('--refit', action='store_true', help='Train all three forecasting stages first.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    payload = edge_inputs.prepare(baseline.TRAIN, args.archive)
    graphs = payload['graphs']
    if args.refit:
        models, _, _ = baseline.fit(graphs, args.seed)
    else:
        torch.manual_seed(args.seed)
        models = (baseline.Temporal().eval(), baseline.CoarseFlow(graphs['train'].flow.shape[1]).eval(),
                  baseline.GraphProposal(graphs['train'].edge_features.shape[1]).eval())
    result = dict(seed=args.seed, refit=args.refit, checks=check(payload, models, args.seed))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
