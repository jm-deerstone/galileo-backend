from datetime import datetime

import pandas as pd
import numpy as np
from fastapi import HTTPException
import builtins

# 1) Define a minimal, safe builtins dict
SAFE_BUILTINS = {
    'None': None,
    'True': True,
    'False': False,
    'len': len,
    'min': min,
    'max': max,
    'range': range,
    'tuple': tuple,
    'datetime': datetime,
    'int': int
    # add any safe helpers you trust...
}

# 2) A helper to compile & run user code
def run_custom_step(df: pd.DataFrame, code: str, params: dict) -> pd.DataFrame:
    # Wrap user code in a function definition if they didn’t already
    # Expect the user to define `def step(df, params): ... return df`
    namespace: dict = {}
    globals_dict = {
        '__builtins__': SAFE_BUILTINS,
        'pd': pd,             # allow pandas
        'np': np,             # optional
    }

    try:
        compiled = compile(code, '<user-code>', 'exec')
        exec(compiled, globals_dict, namespace)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error compiling custom code: {e}")

    if 'step' not in namespace or not callable(namespace['step']):
        raise HTTPException(
            status_code=400,
            detail="Custom code must define a function `step(df, params)`."
        )

    try:
        result = namespace['step'](df.copy(), params or {})
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error running custom step: {e}")

    if not isinstance(result, pd.DataFrame):
        raise HTTPException(status_code=400, detail="Custom step must return a pandas DataFrame.")

    return result


def run_custom_join(left_df: pd.DataFrame,
                    right_df: pd.DataFrame,
                    code: str,
                    params: dict) -> pd.DataFrame:
    """
    Expects user code defining:
        def join_step(left, right, params):
            ...
            return df
    """
    namespace: dict = {}
    globals_dict = {
        '__builtins__': SAFE_BUILTINS,
        'pd': pd,
        'np': np,
    }

    try:
        compiled = compile(code, '<user-join>', 'exec')
        exec(compiled, globals_dict, namespace)
    except Exception as e:
        raise HTTPException(400, detail=f"Error compiling custom join: {e}")

    fn = namespace.get('join_step')
    if not callable(fn):
        raise HTTPException(400, detail="Your code must define `def join_step(left, right, params):`")

    try:
        result = fn(left_df.copy(), right_df.copy(), params or {})
    except Exception as e:
        raise HTTPException(400, detail=f"Error running custom join: {e}")

    if not isinstance(result, pd.DataFrame):
        raise HTTPException(400, detail="Custom join must return a pandas DataFrame")

    return result