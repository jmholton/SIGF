import os
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    """Copy top-level nanobragg2_calibration.json alongside sim_reso_mtz.py in built wheels."""

    def run(self) -> None:
        super().run()
        here = os.path.dirname(os.path.abspath(__file__))
        cal_name = "nanobragg2_calibration.json"
        cal_src = os.path.join(here, cal_name)
        if not os.path.isfile(cal_src):
            raise FileNotFoundError(
                f"Required calibration data file missing from source tree: {cal_src}"
            )
        self.copy_file(cal_src, os.path.join(self.build_lib, cal_name))


setup(
    license="MIT",
    py_modules=["sim_reso_mtz", "deduce_mtz_params"],
    cmdclass={"build_py": build_py},
)
