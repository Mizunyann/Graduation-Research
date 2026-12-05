"""core/variable_spec.py のテスト。区分の組み合わせの決まり(Research-Spec.md 6.1節)。"""

import pytest

from core.variable_spec import Form, Role, Seasonal, VariableSpec


def _spec(role=Role.ENDOGENOUS, form=Form.LOG100, seasonal=Seasonal.X13, is_target=False):
    return VariableSpec("x", "変数", role, form, seasonal, "兆円", is_target)


def test_valid_specs():
    assert not _spec(is_target=True).is_dummy
    dummy = _spec(Role.EXOGENOUS, Form.BINARY, Seasonal.NONE)
    assert dummy.is_dummy


def test_target_must_be_endogenous():
    with pytest.raises(ValueError):
        _spec(role=Role.TREATMENT, is_target=True)


def test_dummy_must_be_exogenous():
    with pytest.raises(ValueError):
        _spec(Role.ENDOGENOUS, Form.BINARY, Seasonal.NONE)


def test_dummy_is_not_seasonally_adjusted():
    with pytest.raises(ValueError):
        _spec(Role.EXOGENOUS, Form.BINARY, Seasonal.X13)


def test_plot_label_must_match_label_without_newlines():
    def make(plot_label):
        exo = (Role.EXOGENOUS, Form.LOG100, Seasonal.NONE, "")
        return VariableSpec("x", "海外の実質GDP", *exo, plot_label=plot_label)

    assert make("海外の\n実質GDP").plot_label == "海外の\n実質GDP"
    assert make(None).plot_label is None
    with pytest.raises(ValueError, match="plot_label"):
        make("海外の\n名目GDP")
