"""Test functions for exception handling in layer_wrapper.py."""

import os

import pytest
from astropy.io import fits
from pyimcom.layer_wrapper import build_all_layers


class _BadConfig:
    """just an interface for raising an exception"""

    def __init__(self, d):
        self.inpath = str(d) + "/junk"


def test_layer_exception(tmp_path):
    """Test function."""

    tmp_path = str(tmp_path)
    os.makedirs(tmp_path + "/badfiles", exist_ok=True)
    for obsid in range(100, 105):
        fits.PrimaryHDU().writeto(tmp_path + f"/badfiles/junk_{obsid:d}_10.fits", overwrite=True)

    cfg = _BadConfig(tmp_path + "/badfiles")
    with pytest.raises(Exception, match=r".*instances of build_one_layer failed.*"):
        build_all_layers(cfg)
