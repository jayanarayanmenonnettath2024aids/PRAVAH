import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from pravah.experiments.road_assignment import assign


def test_tree_loading_on_a_line_with_a_branch():
    # 0 -1- 1 -1- 2 -1- 3, and a slow detour 0 -5- 3; districts sit on vertices 0, 2, 3
    eu, ev, hr = np.array([0, 1, 2, 0]), np.array([1, 2, 3, 3]), np.array([1.0, 1.0, 1.0, 5.0])
    n = 4
    G = coo_matrix((np.r_[hr, hr], (np.r_[eu, ev], np.r_[ev, eu])), shape=(n, n)).tocsr()
    E = csr_matrix((np.r_[np.arange(4), np.arange(4)] + 1, (np.r_[eu, ev], np.r_[ev, eu])), shape=(n, n))
    snap = np.array([0, 2, 3])
    OD = np.array([[0, 10, 5], [0, 0, 0], [0, 0, 0.0]])   # 10 to vertex 2, 5 to vertex 3
    load = assign([OD], snap, G, E, 4)[0]
    assert np.allclose(load, [15, 15, 5, 0])            # detour edge unused
