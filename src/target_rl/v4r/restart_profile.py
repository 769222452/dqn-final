"""A predeclared whole-policy seed-23 restart; no controller or learning changes."""


def expected_config():
    from .decision_profile import expected_config as original
    cfg = original()
    cfg['experiment']['tag'] = 'v4r_decision_restart_s23_20261205'
    cfg['v4r']['profile'] = 'v4r_decision_restart_s23_20261205'
    cfg['v4r']['training_seeds'] = [23]
    return cfg
