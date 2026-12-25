from .dmcontrol import DMControlSuite
from .gym import GymSuite
from .humanenv import HumanenvSuite
from .minari import MinariSuite
from .ogbench import OGBenchSuite

SUITES = {
    "gym": GymSuite,
    "humanenv": HumanenvSuite,
    "minari": MinariSuite,
    "ogbench": OGBenchSuite,
    "dmcontrol": DMControlSuite,
}


def make_suite(cfg):
    if cfg.suite not in SUITES:
        raise ValueError(f"Unknown suite {cfg.suite}. Choose from {list(SUITES)}")
    return SUITES[cfg.suite](cfg)
