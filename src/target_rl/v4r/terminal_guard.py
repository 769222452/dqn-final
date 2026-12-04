"""Versioned terminal-margin supervision, with the original task return unchanged."""

def expected_config():
    from .hitguard import expected_config as previous
    cfg = previous()
    cfg['experiment']['tag'] = 'v4r_terminal_no_lookahead_24h'
    cfg['v4r']['profile'] = 'v4r_terminal_no_lookahead_24h'
    cfg['v4r']['splits']['acceptance'] = [35000, 35127]
    cfg['v4r']['scenarios_per_batch'] = 128
    # 34000..34063 has never been evaluated; keep the sealed test unchanged.
    cfg['v4r']['terminal_guard'] = dict(
        schema='v4r-terminal-guard/1', endpoint_loss_weight=.1,
        architecture='shared_action_conditioned_16x16',
        action_features='r_w_r2_w2_numeric_legacy_pc',
        balance_parent_outcomes=True,
        balance_scope='bootstrap_training_counts_only',
        endpoint_transform='asinh_error_over_original_tolerance',
        protect_predicted_parent_hit=True, endpoint_spread_beta=1.0,
        require_endpoint_risk_improvement=True, hit_spread_beta=1.0,
        endpoint_rule='paired_linf_asinh_risk_improvement',
        observable_controller_state=True,
    )
    return cfg
