from .hierarchical_orthogonal import OrthogonalProximalHASOP, classify_param

# Backward-compat alias: the optimizer was renamed from HierarchicalOrthogonalOptimizer
# to OrthogonalProximalHASOP in the optimized PMAFusion methodology.
HierarchicalOrthogonalOptimizer = OrthogonalProximalHASOP

__all__ = [
    'OrthogonalProximalHASOP',
    'HierarchicalOrthogonalOptimizer',
    'classify_param',
]
