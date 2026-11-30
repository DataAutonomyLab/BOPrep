import importlib.util
import os

from src.model.agent import NL2SQLer


_DIN_SQL_MOD = None
_MCS_SQL_MOD = None


def _load_din_sql_module():
    global _DIN_SQL_MOD
    if _DIN_SQL_MOD is not None:
        return _DIN_SQL_MOD

    mod_path = os.path.join(os.path.dirname(__file__), "DIN-SQL_BIRD.py")
    spec = importlib.util.spec_from_file_location("src.model.qamodel._din_sql_bird", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load DIN-SQL module from: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _DIN_SQL_MOD = module
    return _DIN_SQL_MOD


def _load_mcs_sql_module():
    global _MCS_SQL_MOD
    if _MCS_SQL_MOD is not None:
        return _MCS_SQL_MOD

    mod_path = os.path.join(os.path.dirname(__file__), "MCS-SQL_BIRD.py")
    spec = importlib.util.spec_from_file_location("src.model.qamodel._mcs_sql_bird", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MCS-SQL module from: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MCS_SQL_MOD = module
    return _MCS_SQL_MOD


def din_sql_predict_one(*args, **kwargs):
    mod = _load_din_sql_module()
    return mod.din_sql_predict_one(*args, **kwargs)


def run_din_sql_for_data(*args, **kwargs):
    mod = _load_din_sql_module()
    return mod.run_din_sql_for_data(*args, **kwargs)


def run_din_sql_on_dataframe(*args, **kwargs):
    mod = _load_din_sql_module()
    return mod.run_din_sql_on_dataframe(*args, **kwargs)


def load_din_sql_eval_records(*args, **kwargs):
    mod = _load_din_sql_module()
    return mod.load_eval_records(*args, **kwargs)


def mcs_sql_predict_one(*args, **kwargs):
    mod = _load_mcs_sql_module()
    return mod.mcs_sql_predict_one(*args, **kwargs)


def run_mcs_sql_for_data(*args, **kwargs):
    mod = _load_mcs_sql_module()
    return mod.run_mcs_sql_for_data(*args, **kwargs)


def run_mcs_sql_on_dataframe(*args, **kwargs):
    mod = _load_mcs_sql_module()
    return mod.run_mcs_sql_on_dataframe(*args, **kwargs)


def load_mcs_sql_eval_records(*args, **kwargs):
    mod = _load_mcs_sql_module()
    return mod.load_eval_records(*args, **kwargs)


__all__ = [
    "NL2SQLer",
    "din_sql_predict_one",
    "run_din_sql_for_data",
    "run_din_sql_on_dataframe",
    "load_din_sql_eval_records",
    "mcs_sql_predict_one",
    "run_mcs_sql_for_data",
    "run_mcs_sql_on_dataframe",
    "load_mcs_sql_eval_records",
]
