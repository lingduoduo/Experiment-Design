"""Restricted execution of generated binary-feature Python, not an OS sandbox."""
import ast
import multiprocessing as mp

import numpy as np
import pandas as pd

_METHODS = {"astype", "fillna", "isin", "isna", "notna", "between", "where",
            "lower", "upper", "strip", "contains", "startswith", "endswith", "len",
            "replace", "clip", "round", "abs"}
_ACCESSORS = {"str", "dt", "index", "day", "month", "year", "hour", "dayofweek"}
_NUMPY = {"where", "select", "isfinite", "isnan", "abs", "log1p", "sqrt", "nan"}
_PANDAS = {"to_datetime", "to_numeric", "DataFrame", "Series"}
_BUILTINS = {"int": int, "float": float, "str": str, "bool": bool}
_NODES = {ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store,
          ast.Constant, ast.Subscript, ast.List, ast.Tuple, ast.Dict, ast.Attribute,
          ast.Call, ast.keyword, ast.BinOp, ast.UnaryOp, ast.Compare,
          ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.BitAnd, ast.BitOr,
          ast.Invert, ast.USub, ast.UAdd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
          ast.Gt, ast.GtE}


def check_code(code):
    if not isinstance(code, str) or not code.strip() or len(code) > 40000:
        raise ValueError("code must be a nonempty string of at most 40000 characters")
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 8000:
        raise ValueError("generated code is too complex")
    for node in ast.walk(tree):
        if type(node) not in _NODES:
            raise ValueError(f"unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError("private names are forbidden")
            if isinstance(node.ctx, ast.Store) and node.id in {"np", "pd", *_BUILTINS}:
                raise ValueError("cannot overwrite execution helpers")
        if isinstance(node, ast.Attribute):
            root = node.value.id if isinstance(node.value, ast.Name) else None
            allowed = _NUMPY if root == "np" else _PANDAS if root == "pd" else _METHODS | _ACCESSORS
            if node.attr not in allowed or isinstance(node.ctx, ast.Store):
                raise ValueError(f"unsupported attribute: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTINS:
                    raise ValueError(f"unsupported call: {node.func.id}")
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("indirect calls are forbidden")
    return tree


def _execute(program, frame, columns):
    namespace = {"__builtins__": _BUILTINS, "pd": pd, "np": np,
                 "df": frame.copy(deep=True), "out": pd.DataFrame(index=frame.index)}
    exec(program, namespace)
    result = namespace["out"]
    if not isinstance(result, pd.DataFrame) or not result.index.equals(frame.index):
        raise ValueError("out must be a DataFrame preserving input rows and index")
    if list(result.columns) != list(columns):
        raise ValueError("out columns must match rule IDs in their original order")
    if result.isna().any().any() or not all(pd.api.types.is_numeric_dtype(t) for t in result.dtypes):
        raise ValueError("rule outputs must be nonmissing numeric binary values")
    if not result.isin([0, 1]).all().all():
        raise ValueError("rule outputs must be binary (0 or 1)")
    return result.astype(float)


def _worker(connection, jobs, frame):
    try:
        outputs = []
        for code, input_columns, rule_ids in jobs:
            program = compile(check_code(code), "<featllm-generated>", "exec")
            outputs.append(_execute(program, frame.loc[:, list(input_columns)], rule_ids))
        connection.send((True, outputs))
    except Exception as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def run_rule_programs(jobs, frame, timeout=15.0):
    """Run several generated programs in ONE child process.

    ``jobs`` is a list of ``(code, input_columns, rule_ids)``; each program sees
    a copy of ``frame[input_columns]`` and must fill ``out[rule_id]`` with 0/1.
    Returns one float DataFrame per job. The deadline is ``timeout`` per job.
    The AST allowlist and process timeout do not provide memory or OS isolation.
    """
    jobs = [(code, tuple(cols), list(ids)) for code, cols, ids in jobs]
    if not jobs:
        raise ValueError("provide at least one program")
    for code, _, _ in jobs:
        check_code(code)
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not np.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, jobs, frame), daemon=True)
    try:
        process.start()
        writer.close()
        if not reader.poll(timeout * len(jobs)):
            raise TimeoutError(f"rule execution exceeded {timeout} seconds per program")
        try:
            success, result = reader.recv()
        except EOFError as exc:
            raise RuntimeError("rule worker exited without a result") from exc
        if not success:
            raise ValueError(result)
        return result
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        reader.close()
        writer.close()


def run_rule_code(code, frame, columns, timeout=15.0):
    """Run generated row-wise code on copied predictors; return binary features."""
    return run_rule_programs([(code, frame.columns, columns)], frame, timeout)[0]
