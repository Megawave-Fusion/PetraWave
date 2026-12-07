"""Boundary ownership regressions for the 14-block EM2Da TORIC path."""

from petram.phys.em2da.em2da_e import EM2Da_E


def test_prescribed_e_does_not_constrain_toric_auxiliaries():
    boundary = EM2Da_E()
    boundary._sel_index = [11, 12]
    assert boundary.get_essential_idx(0) == [11, 12]
    assert boundary.get_essential_idx(1) == [11, 12]
    for kfes in range(2, 14):
        assert boundary.get_essential_idx(kfes) == []


if __name__ == "__main__":
    test_prescribed_e_does_not_constrain_toric_auxiliaries()
    print("boundary ownership PASS")
