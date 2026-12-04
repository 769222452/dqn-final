"""Frozen auxiliary hit-advantage experiment on the earlier-window API."""


def expected_config():
    from .pcinit_early import expected_config as previous
    cfg = previous()
    cfg['experiment']['tag'] = 'v4r_pcinit_hitguard_no_lookahead_24h'
    cfg['v4r']['profile'] = 'v4r_pcinit_hitguard_no_lookahead_24h'
    cfg['v4r']['splits']['acceptance'] = [33000, 33127]
    cfg['v4r']['splits']['test'] = [34000, 34063]
    cfg['v4r']['hitguard'] = dict(
        schema='v4r-hitguard/1',
        hit_loss_weight=1.0,
        hit_mean_floor=0.0,
        choose_margin_requires_nonnegative_hit_gain=True,
        target_max_draws=2000000,
    )
    return cfg
