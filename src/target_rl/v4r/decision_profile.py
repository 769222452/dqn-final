"""Independent decision-aligned revision; inherited physics stays frozen."""


def expected_config():
    from .terminal_guard import expected_config as previous
    cfg = previous()
    cfg['experiment']['tag'] = 'v4r_decision_no_lookahead_20261205'
    cfg['v4r']['profile'] = 'v4r_decision_no_lookahead_20261205'
    # The continuous endpoint heads stay supervised, never veto deployment.
    cfg['v4r']['terminal_guard']['require_endpoint_risk_improvement'] = False
    cfg['v4r']['terminal_guard']['protect_predicted_parent_hit'] = False
    cfg['v4r']['decision_learning'] = dict(
        schema='v4r-decision-learning/1',
        action_balance='half_uniform_half_observed_outcome_classes',
        ranking_weight=0.25,
        checkpoint='scenario_oob_return_with_nonnegative_net_hits',
        checkpoint_margin=0.03,
        score_betas=[0.0, 0.5, 1.0],
        margins=[0.0, 0.01, 0.03],
        calibration='inner_grouped_real_return_nonnegative_net_hits',
        support='group_excluded_nearest_rms',
        support_quantile=0.95,
        endpoint_use='auxiliary_only',
        hit_head_use='supervision_only_real_hit_gate',
        fit_steps=3000,
        checkpoint_every=100,
    )
    return cfg
