import numpy

from xdsl.ir import Dialect
from xdsl.passes import ModulePass
from xdsl.universe import Universe

numpy.array([1, 2, 3])

class PluginPass(ModulePass):
    name = "plugin-pass"
