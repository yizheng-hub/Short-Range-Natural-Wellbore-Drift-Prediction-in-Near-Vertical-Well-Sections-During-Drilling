import numpy as np
import pandas as pd
from multi_horizon.learning import calibrated_vector, two_frame_forecast


def test_delayed_release():
    df = pd.DataFrame(dict(well_id_std="W01", source=1, MD=[0.,30.,60.],
        reference_along=1., reference_cross=0., combined_along=0., combined_cross=0.,
        scale=1., pred_proj=0., actual_proj=.08, p_same=.5, gap=30., age=0.,
        release=[30.,60.,90.], has_previous=True, cohort="station_pair",
        pred_along=0., pred_cross=0., truth_along=.08, truth_cross=.02))
    z = calibrated_vector(df)
    np.testing.assert_allclose(z[:2], 0)
    assert (z[2] > 0).all()


def test_local_fit_and_fallback():
    rng = np.random.default_rng(16)
    h = rng.normal(size=(202,30))
    u = np.tile([1.,0.], (202,1))
    v = np.tile([0.,1.], (202,1))
    history = (h,u,v,np.arange(202)!=201)
    base = np.ones((2,2))*.01
    y = two_frame_forecast(history,h[:, :2],h[:, :2],np.arange(200),
        np.array([200,201]),np.ones(200),base,np.ones(2))
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[1],base[1])
    assert y[0,0] == base[0,0]
