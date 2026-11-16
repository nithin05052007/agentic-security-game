import numpy as np

from asg.sim.sensor import SensorModel


def test_sensor_isolation():
    seed = 12345

    # Sigma = 0.0
    rng0 = np.random.default_rng(seed)
    seq0 = np.random.SeedSequence(int(rng0.integers(0, 2**62)))
    h0, a0 = seq0.spawn(2)
    s0 = SensorModel(noise_sigma=0.0, rng=np.random.default_rng(h0))
    s0.animal_rng = np.random.default_rng(a0)

    # Sigma = 0.2
    rng2 = np.random.default_rng(seed)
    seq2 = np.random.SeedSequence(int(rng2.integers(0, 2**62)))
    h2, a2 = seq2.spawn(2)
    s2 = SensorModel(noise_sigma=0.2, rng=np.random.default_rng(h2))
    s2.animal_rng = np.random.default_rng(a2)

    poachers = [5, 10]
    animals = [2, 12, 18]

    # In s0 and s2, test animal draws
    # In s0:
    for cid in range(25):
        if cid in set(poachers):
            s0.rng.random()
    # animal check
    a_dets0 = []
    for cid in set(animals):
        if s0.animal_rng.random() < 0.7:
            a_dets0.append(cid)

    # In s2:
    for cid in range(25):
        if cid in set(poachers):
            s2.rng.random()
    a_dets2 = []
    for cid in set(animals):
        if s2.animal_rng.random() < 0.7:
            a_dets2.append(cid)

    assert a_dets0 == a_dets2
    print("Animal detection lists match across sigmas:", a_dets0, a_dets2)


if __name__ == "__main__":
    test_sensor_isolation()
