

class LogicalOperator:
    def __init__(self, type, req, cols):
        self.type = type
        self.req = req
        self.cols = cols
    
    def __str__(self):
        return f'{self.type}(req="{self.req}", cols={self.cols})'

class AugmentOp(LogicalOperator):
    def __init__(self, req, cols):
        super().__init__('Augment', req, cols)

    def __str__(self):
        new_col = getattr(self, "new_column", None)
        if isinstance(new_col, str) and len(new_col.strip()) > 0:
            return f'{self.type}(req="{self.req}", cols={self.cols}, new_column="{new_col}")'
        return super().__str__()

class NormalizeOp(LogicalOperator):
    def __init__(self, req, col):
        super().__init__('Normalize', req, [col])

class FilterOp(LogicalOperator):
    def __init__(self, req, cols):
        super().__init__('Filter', req, cols)


class JoinOp(LogicalOperator):
    def __init__(self, req, join_columns, left_alias=None, right_alias=None):
        cols = []
        if isinstance(join_columns, list):
            for c in join_columns:
                if not isinstance(c, str):
                    continue
                x = c.strip()
                if len(x) == 0:
                    continue
                if x not in cols:
                    cols.append(x)
        super().__init__("Join", req, cols)
        self.join_columns = cols
        if isinstance(left_alias, str) and len(left_alias.strip()) > 0:
            self.left_alias = left_alias.strip()
        if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
            self.right_alias = right_alias.strip()

    def __str__(self):
        alias_bits = []
        left_alias = getattr(self, "left_alias", None)
        right_alias = getattr(self, "right_alias", None)
        if isinstance(left_alias, str) and len(left_alias.strip()) > 0:
            alias_bits.append(f'left_alias="{left_alias}"')
        if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
            alias_bits.append(f'right_alias="{right_alias}"')
        alias_text = ", " + ", ".join(alias_bits) if len(alias_bits) > 0 else ""
        return f'{self.type}(req="{self.req}", join_columns={self.join_columns}{alias_text})'
