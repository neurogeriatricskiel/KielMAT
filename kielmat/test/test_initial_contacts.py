import numpy as np
import pandas as pd

from kielmat.modules.icd import ParaschivIonescuInitialContactDetection


def test_periodic_signal_produces_initial_contacts():
    """A swallowed preprocessing error must not look like a silent recording."""
    fs = 40
    t = np.arange(10 * fs) / fs
    data = pd.DataFrame({"z": 9.81 * np.sin(2 * np.pi * 2 * t)})
    detector = ParaschivIonescuInitialContactDetection()
    detector.detect(accel_data=data, sampling_freq_Hz=fs, v_acc_col_name="z")

    onsets = detector.initial_contacts_["onset"].to_numpy()
    assert len(onsets) > 0
    assert np.all((onsets >= 0) & (onsets < 10))
    assert np.all(np.diff(onsets) > 0)
