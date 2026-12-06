"""eval_suite --scenario-scale: the standard crowd encounter, stretched (same random draws)."""
import numpy as np
import pytest

from envs import scenarios
from eval_suite import scaled_scenario


@pytest.mark.parametrize('name', ['headon', 'crossing', 'flythrough', 'swap'])
def test_scale_one_is_the_standard_draw_and_scale_stretches_about_the_spawns_centre(name):
    base_s, base_g = scenarios.GENERATORS[name](np.random.RandomState(7), 8)
    one_s, one_g = scaled_scenario(name, np.random.RandomState(7), 8, 1.0)
    for k in base_s:
        assert np.allclose(one_s[k], base_s[k]) and np.allclose(one_g[k], base_g[k])
    s3, g3 = scaled_scenario(name, np.random.RandomState(7), 8, 3.0)
    c = np.mean([v[:2] for v in base_s.values()], axis=0)
    for k in base_s:
        assert np.allclose(np.array(s3[k][:2]) - c, 3.0 * (np.array(base_s[k][:2]) - c))
        assert np.allclose(np.array(g3[k][:2]) - c, 3.0 * (np.array(base_g[k][:2]) - c))
        assert s3[k][2] == base_s[k][2] and g3[k][2] == base_g[k][2]


def test_scale_must_be_positive():
    with pytest.raises(ValueError):
        scaled_scenario('headon', np.random.RandomState(0), 4, 0.0)
