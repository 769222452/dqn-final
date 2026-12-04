"""Independent earlier-window experiment; learning and certified physics unchanged."""


def expected_config():
    from .pcinit import expected_config as previous
    cfg = previous()
    cfg['experiment']['tag'] = 'v4r_pcinit_early_no_lookahead_24h'
    cfg['v4r']['profile'] = 'v4r_pcinit_early_no_lookahead_24h'
    cfg['v4r']['trust']['decision_times_s'] = [1152, 1056, 960, 864, 768, 672, 576, 480]
    cfg['v4r']['splits']['acceptance'] = [31000, 31127]
    cfg['v4r']['splits']['test'] = [32000, 32063]
    return cfg
