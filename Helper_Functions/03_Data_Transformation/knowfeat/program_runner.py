"""Allowlisted generated Python execution. This is not an OS security sandbox."""
import ast
import multiprocessing as mp
import numbers

import numpy as np
import pandas as pd

_METHODS = {"copy", "astype", "fillna", "replace", "clip", "round", "abs", "isin",
            "isna", "notna", "where", "mask", "between", "drop", "map", "lower",
            "upper", "strip", "contains", "startswith", "endswith", "len", "split",
            "get", "extract", "slice", "floor", "ceil"}
_ACCESSORS = {"str", "dt", "index", "columns", "loc", "iloc", "day", "month", "year",
              "hour", "minute", "dayofweek", "dayofyear", "quarter", "is_month_end"}
_NUMPY = {"where", "select", "log", "log1p", "sqrt", "exp", "abs", "minimum", "maximum",
          "clip", "isfinite", "isnan", "nan", "inf"}
_STATISTICS = {"frequency", "group_stat"}
_PANDAS = {"to_datetime", "to_numeric", "cut", "Series", "DataFrame", "concat"}
_BUILTINS = {"int": int, "float": float, "str": str, "bool": bool, "abs": abs,
             "len": len, "range": range, "enumerate": enumerate, "zip": zip,
             "list": list, "dict": dict, "tuple": tuple, "min": min, "max": max, "round": round}
_NODES = {ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
          ast.Assign, ast.AugAssign, ast.Expr, ast.If, ast.For, ast.Pass,
          ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice,
          ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Attribute, ast.Call, ast.keyword,
          ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
          ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
          ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert, ast.USub, ast.UAdd,
          ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
          ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot}


def validate_program(code):
    if not isinstance(code, str) or not code.strip() or len(code) > 50000:
        raise ValueError("provide a Python program of 1–50000 characters")
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("define exactly one function: generate_feature(df)")
    function = tree.body[0]
    args = function.args
    if (function.name != "generate_feature" or function.decorator_list or function.returns
            or len(args.args) != 1 or args.posonlyargs or args.kwonlyargs
            or args.defaults or args.kw_defaults or args.vararg or args.kwarg
            or args.args[0].annotation):
        raise ValueError("use generate_feature(df) with one argument, no annotations or decorators")
    nodes = list(ast.walk(tree))
    if len(nodes) > 10000:
        raise ValueError("program is too complex")
    for node in nodes:
        if type(node) not in _NODES:
            raise ValueError(f"unsupported Python syntax: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and node is not function:
            raise ValueError("nested functions are unsupported")
        if isinstance(node, (ast.Name, ast.arg)):
            name = node.id if isinstance(node, ast.Name) else node.arg
            if name.startswith("_"):
                raise ValueError("private names are forbidden")
            if ((isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
                    or isinstance(node, ast.arg)) and name in {"pd", "np", "fe", "generate_feature", *_BUILTINS}:
                raise ValueError("cannot overwrite execution helpers")
        if isinstance(node, ast.Attribute):
            root = node.value.id if isinstance(node.value, ast.Name) else None
            allowed = (_NUMPY if root == "np" else _PANDAS if root == "pd"
                       else _STATISTICS if root == "fe" else _METHODS | _ACCESSORS)
            if node.attr not in allowed or isinstance(node.ctx, ast.Store):
                raise ValueError(f"unsupported attribute: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTINS:
                    raise ValueError(f"unsupported function call: {node.func.id}")
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("indirect calls are forbidden")
    return tree


class TrainingStatistics:
    """Fitted frequency/group statistics shared from training to validation/test."""
    def __init__(self, state=None):
        self.fitting = state is None
        self.state = {} if state is None else dict(state)
        self.used = set()

    def _mapping(self, key, signature, build):
        if not isinstance(key, str) or not key or key in self.used:
            raise ValueError("use a unique nonempty key for each statistical feature")
        self.used.add(key)
        if self.fitting:
            self.state[key] = (signature, build())
        if key not in self.state or self.state[key][0] != signature:
            raise ValueError(f"statistical feature changed since training: {key}")
        return self.state[key][1]

    def frequency(self, values, key):
        if not isinstance(values, pd.Series):
            raise ValueError("frequency expects a Series")
        mapping = self._mapping(key, ("frequency", values.name),
                                lambda: values.value_counts(normalize=True))
        return values.astype(object).map(mapping).fillna(0).astype(float)

    def group_stat(self, groups, values, key, statistic="mean"):
        if statistic not in {"mean", "median", "min", "max", "std", "nunique"}:
            raise ValueError("unsupported group statistic")
        if not isinstance(groups, pd.Series) or not isinstance(values, pd.Series):
            raise ValueError("group_stat expects group and value Series")
        if not groups.index.equals(values.index):
            raise ValueError("group/value indices must match")
        mapping = self._mapping(key, ("group_stat", groups.name, values.name, statistic),
            lambda: pd.DataFrame({"group": groups.to_numpy(), "value": values.to_numpy()})
                      .groupby("group")["value"].agg(statistic))
        return groups.astype(object).map(mapping).astype(float)


def _execute(program, frame, state=None):
    statistics = TrainingStatistics(state)
    namespace = {"__builtins__": _BUILTINS, "np": np, "pd": pd, "fe": statistics}
    exec(program, namespace)
    output = namespace["generate_feature"](frame.copy(deep=True))
    if not isinstance(output, pd.Series) or len(output) != len(frame) or not output.index.equals(frame.index):
        raise ValueError("generate_feature must return a Series preserving row count, order, and index")
    if not pd.api.types.is_numeric_dtype(output):
        raise ValueError("generate_feature must return numeric values")
    if not statistics.fitting and statistics.used != set(statistics.state):
        raise ValueError("statistical features must be called consistently on every batch")
    output = output.astype(float).replace([np.inf, -np.inf], np.nan)
    return output, statistics.state


def _worker(connection, code, jobs, fitted_statistics):
    try:
        program = compile(validate_program(code), "<knowfeat-generated>", "exec")
        outputs = []
        for train, valid in jobs:
            transformed_train, state = _execute(program, train, fitted_statistics)
            transformed_valid = None if valid is None else _execute(program, valid, state)[0]
            outputs.append((transformed_train, transformed_valid, state))
        connection.send((True, outputs))
    except Exception as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def run_program(code, jobs, timeout=30.0, fitted_statistics=None):
    """Transform (train, optional validation) pairs in ONE spawned worker.

    Each pair fits its own statistical state on training rows only. Pass a saved
    fitted_statistics dictionary for inference with frozen training statistics.
    Returns (transformed_train, transformed_validation, state) per pair. timeout
    covers the entire worker, including startup; it does not limit model fitting
    or memory. Use OS isolation for untrusted generated Python.
    """
    validate_program(code)
    if (isinstance(timeout, bool) or not isinstance(timeout, numbers.Real)
            or not np.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    jobs = list(jobs)
    if not jobs or not all(isinstance(train, pd.DataFrame) and
                          (valid is None or isinstance(valid, pd.DataFrame)) for train, valid in jobs):
        raise ValueError("provide (training DataFrame, optional validation DataFrame) pairs")
    return _run_worker(_worker, (code, jobs, fitted_statistics), timeout)


def _run_worker(worker, arguments, timeout):
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(writer, *arguments), daemon=True)
    try:
        process.start()
        writer.close()
        if not reader.poll(timeout):
            raise TimeoutError(f"generated program exceeded {timeout} seconds")
        try:
            success, outputs = reader.recv()
        except EOFError as exc:
            raise RuntimeError("program worker exited without a result") from exc
        if not success:
            raise ValueError(outputs)
        return outputs
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        reader.close()
        writer.close()


def _artifact_worker(connection, jobs, frame):
    try:
        outputs = []
        for code, columns, state in jobs:
            program = compile(validate_program(code), "<knowfeat-replay>", "exec")
            outputs.append(_execute(program, frame.loc[:, list(columns)], state)[0])
        connection.send((True, outputs))
    except Exception as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def run_feature_programs(jobs, frame, timeout=30.0):
    """Replay independent saved features in one worker under a total deadline."""
    jobs = list(jobs)
    if not jobs:
        return []
    if (isinstance(timeout, bool) or not isinstance(timeout, numbers.Real)
            or not np.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    for code, _, _ in jobs:
        validate_program(code)
    return _run_worker(_artifact_worker, (jobs, frame), timeout)
