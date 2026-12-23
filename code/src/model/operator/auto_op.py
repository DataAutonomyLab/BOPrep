from src.tools.utils import parse_any_string
from global_values import NAMES
from .physical_ops import (
    GenNewCol,
    ExtractColumn,
    CalculateColumn,
    BooleanColumn,
    CombineColumn,
    InnerEquiJoin,
    LeftEquiJoin,
    RightEquiJoin,
)
from .standardize_datetime import StandDatetime
from .standardize_numerical import StandNumerical
import re

class AutoOP:
    class_dic = {
        NAMES['GEN_NEW_COL']: GenNewCol,
        NAMES['EXT_COL']: ExtractColumn,
        NAMES['CAL_COL']: CalculateColumn,
        NAMES['BOOL_COL']: BooleanColumn,
        NAMES['COMB_COL']: CombineColumn,

        
        NAMES['STAND_DATETIME']: StandDatetime,
        NAMES['STAND_NUMERICAL']: StandNumerical,
        NAMES['INNER_EQUI_JOIN']: InnerEquiJoin,
        NAMES['LEFT_EQUI_JOIN']: LeftEquiJoin,
        NAMES['RIGHT_EQUI_JOIN']: RightEquiJoin,
    }
    Aug_dic = {
        NAMES['GEN_NEW_COL']: GenNewCol,
        NAMES['EXT_COL']: ExtractColumn,
        NAMES['CAL_COL']: CalculateColumn,
        NAMES['BOOL_COL']: BooleanColumn,
        NAMES['COMB_COL']: CombineColumn,
    }
    Nor_dic = {
        NAMES['STAND_DATETIME']: StandDatetime,
        NAMES['STAND_NUMERICAL']: StandNumerical,
    }
    Join_dic = {
        NAMES['INNER_EQUI_JOIN']: InnerEquiJoin,
        NAMES['LEFT_EQUI_JOIN']: LeftEquiJoin,
        NAMES['RIGHT_EQUI_JOIN']: RightEquiJoin,
    }

    def deduce_op(op_str:str, type:str='Augment'):
        if type == 'Augment':
            tar_dic = AutoOP.Aug_dic
        elif type == 'Normalize':
            tar_dic = AutoOP.Nor_dic
        elif type == 'Join':
            tar_dic = AutoOP.Join_dic
        else:
            raise ValueError(f'E: Unsupported operator type for deduce_op: {type}')
        text = parse_any_string(op_str).strip().strip("`").strip()
        for key in tar_dic:
            if text.startswith(key):
                return tar_dic[key]
        # Fallback: extract first valid operator call even if prefixed by labels/text.
        for key in tar_dic:
            m = re.search(rf"{re.escape(key)}\s*\(", text)
            if m is not None:
                return tar_dic[key]
        raise ValueError(f'E: Function name not found in the output. The function name should be one of the {tar_dic.keys()}')
