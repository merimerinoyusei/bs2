import ctypes
from functools import lru_cache
import math
from pathlib import Path

from .matrix_search import MatrixMCTS
from .strategy import strategic_value

_library=None
_error=None
try:
    _library=ctypes.CDLL(str(Path(__file__).parent/'native/bs2_eval.dll'))
    _function=_library.strategy_raw
    _function.argtypes=[ctypes.POINTER(ctypes.c_int),*[ctypes.c_int]*5,ctypes.c_double,ctypes.c_double]
    _function.restype=ctypes.c_double
except (OSError,AttributeError) as exc:
    _error=str(exc)
_logs=tuple(math.log1p(i)*0.85 for i in range(122))


@lru_cache(maxsize=30000)
def native_value(state):
    if state.terminal:return state.result
    if _library is None:return strategic_value(state)
    s0,s1=state.snakes
    n0,n1=len(s0.body),len(s1.body)
    if n0>=len(_logs) or n1>=len(_logs):return strategic_value(state)
    raw=[y*11+x for s in state.snakes for x,y in s.body]
    raw += [y*11+x for x,y in state.food]
    array=(ctypes.c_int*len(raw))(*raw)
    value=_function(array,n0,n1,len(state.food),s0.health,s1.health,_logs[n0],_logs[n1])
    return math.tanh(value)*0.95


class NativeMCTS(MatrixMCTS):
    def __init__(self,*args,**kwargs):
        if _library is None:raise RuntimeError('Native evaluator unavailable: '+str(_error))
        super().__init__(*args,**kwargs)

    def _tactics(self,state,depth):
        if state.terminal:return state.result
        if depth==0:return native_value(state)
        return super()._tactics(state,depth)

    def _value(self,state):
        if state.terminal:return state.result
        value=native_value(state)
        if self.evaluator is not None and self.neural_weight:
            _,v=self._evaluate(state)
            value=(1-self.neural_weight)*value+self.neural_weight*v
        return value
