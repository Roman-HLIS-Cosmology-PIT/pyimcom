import os
import urllib.request

import numpy as np
from pyimcom.analysis import ColDescr, OutImage, StarsAnal

EXAMPLE_FILE = (
    "https://github.com/Roman-HLIS-Cosmology-PIT/pyimcom/wiki/test-files/compressiontest_F_02_11.fits"
)


def test_starts(tmp_path):
    """Test function for the StarsAnal class."""

    # Download the test file to `floc`
    tmp_dir = str(tmp_path)
    floc = tmp_dir + "/test_F_02_11.fits"
    urllib.request.urlretrieve(EXAMPLE_FILE, floc)

    # make coadd
    coadded_image = OutImage(floc)
    stars = StarsAnal(coadded_image, layer="gsstar14")
    stars()  # build the subcatalog

    # there should be 18 stars
    assert np.shape(stars.sub_cat) == (18, StarsAnal.ncol)

    # and check the properties of the first one
    assert 9.6872 < stars.sub_cat[0, ColDescr.RA.value] < 9.6873
    assert -44.0962 < stars.sub_cat[0, ColDescr.DEC.value] < -44.0961
    assert 1067.2 < stars.sub_cat[0, ColDescr.X_POS.value] < 1067.7
    assert 1059.2 < stars.sub_cat[0, ColDescr.Y_POS.value] < 1059.7
    assert 5.62 < stars.sub_cat[0, ColDescr.AMPLITUDE.value] < 5.67
    assert (
        0.001
        < np.hypot(stars.sub_cat[0, ColDescr.OFFSET_X.value], stars.sub_cat[0, ColDescr.OFFSET_Y.value])
        < 0.005
    )
    assert 2.18 < stars.sub_cat[0, ColDescr.WIDTH.value] < 2.22
    assert (
        0.0001
        < np.hypot(stars.sub_cat[0, ColDescr.SHAPE_G1.value], stars.sub_cat[0, ColDescr.SHAPE_G2.value])
        < 0.0002
    )
    assert (
        0.0005
        < np.hypot(
            stars.sub_cat[0, ColDescr.FORCED_PLUS.value], stars.sub_cat[0, ColDescr.FORCED_CROSS.value]
        )
        < 0.0015
    )
    assert 57.0 < stars.sub_cat[0, ColDescr.FIDELITY.value] < 58.0
    assert 4.99 < stars.sub_cat[0, ColDescr.COVERAGE.value] < 5.01
    assert 1.0e-6 < stars.sub_cat[0, ColDescr.MEAN_UC.value] < 2.0e-6
    assert 0.16 < stars.sub_cat[0, ColDescr.MEAN_SIGMA.value] < 0.17
    assert 1.0e-4 < stars.sub_cat[0, ColDescr.STD_TSUM.value] < 0.01
    assert 4.9 < stars.sub_cat[0, ColDescr.MEAN_NEFF.value] < 4.95

    # cleanup
    stars.clear()
    os.remove(floc)
