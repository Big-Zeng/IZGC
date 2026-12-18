import multiprocessing as mp

import barrier_scenes6 as BS6


def job(a):
    s = BS6.build("roads", a)
    return len(s["X"])


if __name__ == "__main__":
    with mp.Pool(4) as p:
        print(p.map(job, [0, 1, 2, 3]))
