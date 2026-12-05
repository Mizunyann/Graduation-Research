"""変数のプラグインの登録の一覧(adapters/variables/__init__.py)のテスト。"""

from adapters import sources, variables
from application.preprocess import check_plugins
from core.variable_spec import Role


def test_registered_plugins_follow_registration_rules(tmp_path):
    # 宣言した取得先の名前が、登録した取得先にあるかも確かめる
    by_name = {source.name: source for source in sources.registered(tmp_path, estat_app_id=None)}
    check_plugins(variables.registered(), by_name)


def test_registered_plugins_are_ordered_by_role():
    order = [Role.ENDOGENOUS, Role.EXOGENOUS, Role.TREATMENT]
    roles = [order.index(p.spec.role) for p in variables.registered()]
    assert roles == sorted(roles)


def test_targets_are_the_three_in_the_spec():
    targets = {p.spec.name for p in variables.registered() if p.spec.is_target}
    assert targets == {"real_gdp", "jgb10y", "debt"}
