"""Analytic and independent vertex-quadrature checks of lifetime scans."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from eventcalc.sensitivity import (DecayBatch as _DecayBatch, Geometry, Selection, prepare, integrate,
                         scan_replicas, threshold_intervals, ship_selections)


def DecayBatch(*args, **kwargs):
    # These analytic straight-line fixtures describe electrically neutral daughters.
    kwargs.setdefault('charges', np.zeros(np.asarray(args[1]).shape[:2]))
    return _DecayBatch(*args, **kwargs)


def sample(n=80, seed=137):
    rng = np.random.default_rng(seed)
    m = 3.
    p = rng.normal(size=(n, 3))*[.9, .9, 0.]
    p[:, 2] = rng.uniform(20, 180, n)
    mother = np.column_stack((p, np.sqrt(m*m+(p*p).sum(1))))
    # Three massless particles with equal rest energies, rotated independently
    # for each event. The third can stand for an invisible daughter.
    d = np.zeros((n, 3, 4))
    ring = np.column_stack((np.cos(np.arange(3)*2*np.pi/3),
                            np.sin(np.arange(3)*2*np.pi/3), np.zeros(3)))
    for i in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        d[i, :, :3] = ring@q
    d[:, :, 3] = 1.
    visible = np.ones((n, 3), bool)
    visible[::2, 2] = False
    return DecayBatch(mother, d, visible, np.full(n, 1/n), m,
                     rng.normal(size=(n, 3))*[.03, .03, .2], 'rest')

