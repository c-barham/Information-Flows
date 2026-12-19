"""Revised simulation and analysis pipeline for the JCSS revision.

Modules
-------
simulation : ground-truth DAG, triads, and the message-cascade simulation
te         : transfer entropy (pairwise, conditional, joint, multivariate) and thresholds
baselines  : lagged-correlation network, message-volume and random rankings
metrics    : Katz ranking, rank correlation, edge-level metrics, false-positive taxonomy,
             triad and activity diagnostics
pipeline   : one seeded trial, from graph generation to per-method records

The frozen script ``sim_v3/social_media_data_sim_v3.py`` produced the originally submitted
results and is kept unchanged for provenance.
"""
