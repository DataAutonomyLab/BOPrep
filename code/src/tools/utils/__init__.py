for _module in (
    "create_prompt_of_tables",
    "evaluate",
    "funcs",
    "bm25",
    "standardize",
    "parse_output",
):
    try:
        exec(f"from .{_module} import *")
    except ModuleNotFoundError:
        pass
