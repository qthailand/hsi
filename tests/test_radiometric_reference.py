"""Radiometric references for automatic calibration (Phase 1: core + store).

* Factors fitted on a cube in memory equal the file version bit for bit, and applying them in
  memory gives what ``create_datacube_logic`` writes: the automatic path must be the manual
  calibration, not an approximation of it (test T1 of the proposal).
* ``ReferenceKey``: every camera-setting difference is reported; scan length / speed are not.
* ``RadiometricReferenceStore``: save, activate (one per key), find (age, temperature), and no
  half-written reference after a failure.
"""
import datetime
import json

import numpy as np
import pytest

from modules.contracts import CameraProfile
from modules.cube_io.envi import parse_envi_header, release_band_maps
from modules.radiometric import (REFLECTANCE_PROFILE_DIR, RadiometricReferenceStore, ReferenceKey,
                                 apply_rowwise_factors, compute_rowwise_factors_array, create_datacube_logic,
                                 reference_problems, rowwise_calculation_heavy_logic, scan_temperature_c)

TABLE = REFLECTANCE_PROFILE_DIR / "Spectralon_ref-040.xlsx"
L, S, B = 12, 9, 7
WL = 420.0 + 75.0 * np.arange(B)                  # 420-870 nm, inside the 250-2500 nm table
TZ = datetime.timezone(datetime.timedelta(hours=7))
T0 = datetime.datetime(2026, 11, 4, 10, 0, 0, tzinfo=TZ)

META = {"camera_backend": "poa", "camera_model": "Apollo-M MAX", "camera_serial": "CAMP7161",
        "camera_bin": 2, "raw_inverted": True, "exposure_ms": 10.0, "gain": 100.0, "resolution_nm": 2.0,
        "wavelength_m_nm_per_px": 0.2903, "wavelength_c_nm": 399.791, "full_scale": 65520,
        "smile_corrected": True, "smile_model": "smile_model_bin2.npz",
        "smile_model_created": "2026-11-01T09:00:00", "dark_corrected": True, "hot_pixel_corrected": True,
        "stage_type": "linear", "speed_um_s": 500.0, "distance_mm": 40.0}


def key(**changes):
    meta = {**META, **changes}
    wl = meta.pop("wavelengths", WL)
    lines = meta.pop("lines", L)
    return ReferenceKey.from_scan(meta, wl, lines)


def counts_cube(dtype=np.uint16, seed=0):
    """A white-reference-like cube: vignetting along the slit, lamp shape along the bands."""
    rng = np.random.default_rng(seed)
    vign = 1 - 0.4 * np.linspace(-1, 1, L) ** 2
    lamp = 0.5 + 0.5 * np.sin(np.linspace(0.3, 2.8, B))
    cube = 30000 * vign[:, None, None] * lamp[None, None, :] * (1 + 0.01 * rng.standard_normal((L, S, B)))
    return cube.astype(dtype)


def write_envi(folder, name, cube, interleave):
    data = {"bsq": cube.transpose(2, 0, 1), "bil": cube.transpose(0, 2, 1), "bip": cube}[interleave]
    path = str(folder / f"{name}.{interleave}")
    np.ascontiguousarray(data).tofile(path)
    dtype = {np.dtype(np.uint16): 12, np.dtype(np.float32): 4}[cube.dtype]
    with open(path + ".hdr", "w") as h:
        h.write(f"ENVI\nsamples = {S}\nlines = {L}\nbands = {B}\ndata type = {dtype}\n"
                f"interleave = {interleave}\nbyte order = 0\n"
                "wavelength = {" + ",".join(f"{v:.2f}" for v in WL) + "}\n")
    return path, parse_envi_header(path)


def roi():
    mask = np.zeros((L, S), bool)
    mask[2:10, 1:8] = True
    mask[4, 3] = False                            # a hole, like a cut-out screw
    return mask


@pytest.fixture(autouse=True)
def _release_maps():
    yield
    release_band_maps()


# ── factors from a cube in memory ──────────────────────────────────────────

@pytest.mark.parametrize("dtype,interleave", [(np.uint16, "bsq"), (np.uint16, "bip"), (np.float32, "bil")])
def test_array_factors_equal_the_file_factors_bit_for_bit(tmp_path, dtype, interleave):
    cube = counts_cube(dtype)
    if dtype == np.float32:
        cube[5, 4, 2] = np.nan                     # a NaN pixel inside the ROI is ignored by both
    path, meta = write_envi(tmp_path, "white", cube, interleave)
    from_file = rowwise_calculation_heavy_logic(path, meta, str(TABLE), 3, roi())
    from_array = compute_rowwise_factors_array(cube, meta["wavelength"], str(TABLE), 3, roi(),
                                               source_name="scan 10:00")
    np.testing.assert_array_equal(from_array["factors"], from_file["factors"])
    np.testing.assert_array_equal(from_array["roi_mean_spectrum"], from_file["roi_mean_spectrum"])
    assert from_array["span"] == from_file["span"] == (2, 9)
    assert from_array["reference"]["reflectance_reference_cube"] == "scan 10:00"
    assert from_file["reference"]["reflectance_reference_cube"] == f"white.{interleave}"
    assert from_array["factors"].dtype == np.float32 and from_array["factors"].shape == (L, B)


def test_an_integer_mask_selects_the_same_pixels_as_a_bool_mask(tmp_path):
    """A 0/1 mask (e.g. np.load of a saved mask) must not be taken as row indices."""
    cube = counts_cube(np.float32)
    cube[5] = np.nan                               # a slit row with no valid pixel: uses the fallback
    path, meta = write_envi(tmp_path, "white", cube, "bsq")
    as_bool = rowwise_calculation_heavy_logic(path, meta, str(TABLE), 1, roi())["factors"]
    as_int = rowwise_calculation_heavy_logic(path, meta, str(TABLE), 1, roi().astype(np.uint8))["factors"]
    in_memory = compute_rowwise_factors_array(cube, WL, str(TABLE), 1, roi().astype(np.uint8))["factors"]
    np.testing.assert_array_equal(as_int, as_bool)
    np.testing.assert_array_equal(in_memory, as_bool)


def test_the_linear_window_is_unbiased_where_the_vignetting_falls_off(tmp_path):
    """A 552-row slit whose ends fall smoothly to 55 %: with the plain window mean (20 rows) the end
    rows' factors are biased by about slope x window / 2 (the window is one-sided at the ROI ends):
    5 %; the linear window fit stays within 0.1 %."""
    from modules.radiometric import reflectance_at
    lines, samples, bands = 552, S, B
    falloff = 1.0 - 0.45 * np.linspace(-1, 1, lines) ** 2
    lamp = 20000 + 5000 * np.sin(np.linspace(0.3, 2.8, bands))
    cube = (falloff[:, None, None] * lamp[None, None, :] * np.ones((1, samples, 1))).astype(np.float32)
    mask = np.ones((lines, samples), bool)
    expected, _ = reflectance_at(str(TABLE), WL)

    def worst_row_error(window_fit):
        f = compute_rowwise_factors_array(cube, WL, str(TABLE), 20, mask, window_fit=window_fit)["factors"]
        reflectance = cube[:, 0, :] * f                      # every row, calibrated with its own factors
        return float(np.max(np.abs(reflectance / expected[None, :] - 1)) * 100)

    assert worst_row_error("mean") > 4.0
    assert worst_row_error("linear") < 0.1
    path, meta = write_envi(tmp_path, "falloff", np.ascontiguousarray(cube[:L, :S]), "bip")
    from_file = rowwise_calculation_heavy_logic(path, meta, str(TABLE), 5, roi(), window_fit="linear")
    from_array = compute_rowwise_factors_array(cube[:L, :S], meta["wavelength"], str(TABLE), 5, roi(),
                                               window_fit="linear")
    np.testing.assert_array_equal(from_array["factors"], from_file["factors"])
    assert from_array["window_fit"] == "linear"
    with pytest.raises(ValueError, match="window_fit"):
        compute_rowwise_factors_array(cube, WL, str(TABLE), 5, mask, window_fit="cubic")


def test_array_factors_check_their_input():
    cube = counts_cube()
    with pytest.raises(ValueError, match="6 wavelengths"):
        compute_rowwise_factors_array(cube, WL[:6], str(TABLE), 3, roi())
    with pytest.raises(ValueError, match="mask shape"):
        compute_rowwise_factors_array(cube, WL, str(TABLE), 3, roi()[:, :5])
    with pytest.raises(ValueError, match="does not cover"):
        compute_rowwise_factors_array(cube, WL, str(TABLE), 3, np.zeros((L, S), bool))
    with pytest.raises(ValueError, match="lines, samples, bands"):
        compute_rowwise_factors_array(cube[:, :, 0], WL, str(TABLE), 3, roi())


def test_file_mask_error_comes_before_the_cube_is_read(tmp_path, monkeypatch):
    path, meta = write_envi(tmp_path, "white", counts_cube(), "bip")
    import modules.radiometric.core as core

    def no_read(*a, **k):
        raise AssertionError("the cube was read before the ROI was checked")
    monkeypatch.setattr(core, "_BandReader", no_read)
    with pytest.raises(ValueError, match="mask shape"):
        rowwise_calculation_heavy_logic(path, meta, str(TABLE), 3, roi()[:5])


# ── applying factors in memory ─────────────────────────────────────────────

@pytest.mark.parametrize("factor_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_apply_in_memory_equals_the_exported_cube(tmp_path, dtype, factor_dtype):
    white = counts_cube(dtype, seed=1)
    factors = compute_rowwise_factors_array(white, WL, str(TABLE), 3, roi())["factors"].astype(factor_dtype)
    if factor_dtype == np.float64:
        factors *= 1 + 1e-9                        # values float32 cannot hold: rounding must match too
    factors[:, 0] = np.nan                         # a band outside the table stays NaN
    scan = counts_cube(dtype, seed=2)[:, ::-1]     # another scan of the same rows and bands
    scan = np.ascontiguousarray(scan)
    path, meta = write_envi(tmp_path, "scan", scan, "bip")
    out = str(tmp_path / "scan_cal.bip")
    create_datacube_logic({"raw_filepath": path, "raw_meta": meta, "save_path": out,
                           "crop_coords": (0, S, 0, L), "is_wavelength": True, "band_count": B,
                           "factors": None, "rowwise_factors": factors, "binning_factor": 1,
                           "factor_wavelengths": WL})
    exported = np.fromfile(out, dtype=np.float32).reshape(L, S, B)
    in_memory = apply_rowwise_factors(scan, factors, factor_wavelengths=WL, wavelengths=meta["wavelength"],
                                      rows_per_chunk=5)
    assert in_memory.dtype == np.float32
    np.testing.assert_array_equal(in_memory, exported)
    assert np.isnan(in_memory[:, :, 0]).all()


def test_apply_refuses_factors_of_another_setting():
    scan = counts_cube()
    with pytest.raises(ValueError, match="11 slit rows"):
        apply_rowwise_factors(scan, np.ones((L - 1, B), np.float32))
    with pytest.raises(ValueError, match="6 bands"):
        apply_rowwise_factors(scan, np.ones((L, B - 1), np.float32))
    with pytest.raises(ValueError, match="do not fit"):
        apply_rowwise_factors(scan, np.ones((L, B), np.float32), factor_wavelengths=WL + 75.0, wavelengths=WL)


# ── ReferenceKey ───────────────────────────────────────────────────────────

def test_scan_length_speed_and_frame_rate_do_not_matter():
    assert key().mismatch(key(speed_um_s=2000.0, distance_mm=150.0, frame_rate_hz=30.0)) == []
    assert key().missing() == []


@pytest.mark.parametrize("changes,expected", [
    ({"camera_serial": "OTHER"}, "camera serial: scan OTHER, reference CAMP7161"),
    ({"camera_backend": "genicam"}, "camera backend"),
    ({"camera_bin": 1}, "camera bin: scan 1, reference 2"),
    ({"raw_inverted": False}, "orientation"),
    ({"lines": L + 1}, "slit rows"),
    ({"exposure_ms": 12.0}, "exposure: scan 12 ms, reference 10 ms"),
    ({"gain": 50.0}, "gain: scan 50, reference 100"),
    ({"wavelengths": WL[:-1]}, "bands: Calibration factors for 7 bands"),
    ({"wavelengths": WL + 75.0}, "bands: Calibration factors for 420.00-870.00 nm"),
    ({"resolution_nm": 3.0}, "bin width"),
    ({"wavelength_c_nm": 399.9}, "wavelength offset"),
    ({"wavelength_m_nm_per_px": 0.29}, "wavelength slope"),
    ({"smile_corrected": False}, "smile correction: scan off, reference on"),
    ({"smile_model": "another.npz"}, "smile model: scan another.npz"),
    ({"smile_model_created": "2026-11-04T08:00:00"}, "smile model created"),      # re-fitted, same name
    ({"full_scale": 255}, "data full scale: scan 255, reference 65520"),         # Mono8 instead of Mono12
    ({"dark_corrected": False}, "dark correction: scan off, reference on"),
    ({"hot_pixel_corrected": False}, "hot-pixel correction"),
    ({"stage_type": "rotation"}, "stage type"),
    ({"exposure_ms": None}, "exposure: scan unknown, reference 10 ms"),
    ({"keystone_corrected": True}, "geometry: scan has keystone correction, reference was made without it"),
])
def test_each_setting_difference_is_reported(changes, expected):
    problems = key().mismatch(key(**changes))
    assert len(problems) == 1 and problems[0].startswith(expected), problems
    assert all(p.isascii() for p in problems)       # may end up in an ENVI header


def test_header_values_compare_like_live_values():
    """``metadata_from_header`` gives typed values, an older reader strings: both must match."""
    texts = {k: (str(int(v)) if isinstance(v, bool) else str(v)) for k, v in META.items()}
    assert key().mismatch(ReferenceKey.from_scan(texts, [f"{v:.2f}" for v in WL], str(L))) == []
    assert key(camera_backend="POA").mismatch(key()) == []      # backend case does not matter


@pytest.mark.parametrize("extra", [{}, {"keystone_corrected": True, "keystone_row_margin": [3, 4]}],
                         ids=["smile", "smile+keystone"])
def test_a_scan_reopened_from_its_envi_header_has_the_same_key(tmp_path, extra):
    """The live key (raw + header metadata) and the key of the same scan read back from its
    exported header (``metadata_header_lines`` -> file -> ``metadata_from_header``) match."""
    from modules.cube_io.writers import metadata_from_header, metadata_header_lines
    hdr = tmp_path / "scan.bip.hdr"
    hdr.write_text("ENVI\nsamples = 5\nlines = 12\nbands = 7\ndata type = 12\ninterleave = bip\n"
                   "byte order = 0\n" + "\n".join(metadata_header_lines({**META, **extra}, counts=True)) + "\n"
                   "wavelength = {" + ",".join(f"{v:.2f}" for v in WL) + "}\n")
    meta = parse_envi_header(str(hdr))
    reopened = metadata_from_header(meta)
    from_header = ReferenceKey.from_scan(reopened, meta["wavelength"], meta["lines"])
    live = key(**{k: v for k, v in extra.items() if k != "keystone_row_margin"})
    assert from_header == live           # every key field is a header field
    assert live.mismatch(from_header) == [] and from_header.mismatch(live) == []
    assert ("keystone_corrected" in reopened) == bool(extra)     # absent = no keystone
    if extra:
        assert reopened["keystone_corrected"] is True
        assert reopened["keystone_row_margin"] == "[3, 4]"       # informational text


def test_no_keystone_written_and_false_are_the_same_geometry():
    """``None`` (an old ``reference.json`` / ``flatfield.json`` without the field, or a scan whose
    correction info leaves it out) and ``False`` both mean "no keystone"."""
    old = key().to_dict()
    del old["keystone_corrected"]                      # written before keystone existed
    old_ref = ReferenceKey.from_dict(old)
    assert old_ref.keystone_corrected is None
    assert old_ref.mismatch(key()) == [] and key().mismatch(old_ref) == []
    assert old_ref.mismatch(key(keystone_corrected=False)) == []
    assert key(keystone_corrected=False).mismatch(old_ref) == []


def test_keystone_reference_and_plain_scan_are_refused_both_ways():
    with_ks = key(keystone_corrected=True)
    old = key().to_dict()
    del old["keystone_corrected"]
    plain = ReferenceKey.from_dict(old)
    assert with_ks.mismatch(with_ks) == []
    forward = plain.mismatch(with_ks)                 # reference without, scan with keystone
    assert forward == ["geometry: scan has keystone correction, reference was made without it"
                       " - make a new one with the smile + keystone model"]
    reverse = with_ks.mismatch(plain)                 # reference with, scan without keystone
    assert reverse == ["geometry: scan has no keystone correction, reference was made with it"
                       " - load the smile + keystone model or make a new one"]
    assert all(p.isascii() for p in forward + reverse)
    assert key(keystone_corrected="1").keystone_corrected is True           # header text
    assert ReferenceKey.from_dict(with_ks.to_dict()) == with_ks


def test_band_centres_within_header_rounding_match():
    assert key().mismatch(key(wavelengths=WL + 0.004)) == []


def test_a_key_without_dark_subtraction_or_exposure_cannot_carry_a_reference():
    assert key(dark_corrected=False).missing() == ["dark subtraction was off: factors need dark-subtracted counts"]
    assert "exposure unknown" in key(exposure_ms=None).missing()
    assert "band wavelengths unknown" in key(wavelengths=[]).missing()


def test_key_round_trips_through_json():
    k = key()
    assert ReferenceKey.from_dict(json.loads(json.dumps(k.to_dict()))) == k


def test_scan_temperature_ignores_no_reading_values():
    assert scan_temperature_c({"sensor_temperature_c_start": 24.0, "sensor_temperature_c_end": 26.0}) == 25.0
    assert scan_temperature_c({"sensor_temperature_c_start": -999.0, "sensor_temperature_c_end": 26.0}) == 26.0
    assert scan_temperature_c({"sensor_temperature_c_min": 20.0, "sensor_temperature_c_max": 22.0}) == 21.0
    assert scan_temperature_c({}) is None


# ── the store ──────────────────────────────────────────────────────────────

def save(store, k=None, created=T0, temperature=25.0, activate=True, **kw):
    factors = np.full((L, B), 1e-5, np.float32)
    return store.save(factors, k or key(), reflectance_profile=str(TABLE), avg_window_size=3, mask=roi(),
                      roi_mean_spectrum=np.arange(B, dtype=float), sensor_temperature_c=temperature,
                      info={"source": "scan 10:00", "table_range_nm": [250, 2500]}, created_at=created,
                      activate=activate, **kw)


def test_save_and_load_round_trip(tmp_path):
    store = RadiometricReferenceStore(tmp_path / "radiometric")
    ref = save(store)
    assert ref.id == "ref_20261104_100000"
    again = store.load(ref.id)
    assert again == ref
    np.testing.assert_array_equal(again.factors(), np.full((L, B), 1e-5, np.float32))
    np.testing.assert_array_equal(again.roi_mask(), roi())
    np.testing.assert_array_equal(again.roi_mean_spectrum(), np.arange(B, dtype=float))
    assert again.span == (2, 9) and again.roi_pixels == int(roi().sum())
    assert again.reflectance_profile == "Spectralon_ref-040.xlsx"
    assert again.header_fields() == {"reflectance_reference": "Spectralon_ref-040.xlsx",
                                      "reflectance_reference_cube": "ref_20261104_100000 (scan 10:00)",
                                      "reflectance_reference_rows": "2-9"}
    assert store.active_ids() == [ref.id]
    assert sorted(p.name for p in (tmp_path / "radiometric").iterdir()) == ["active.json", ref.id]


def test_two_references_in_the_same_second_get_their_own_folders(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    first, second = save(store, activate=False), save(store, activate=False)
    assert (first.id, second.id) == ("ref_20261104_100000", "ref_20261104_100000_2")
    assert [r.id for r in store.references()] == [second.id, first.id]


def test_activation_replaces_the_reference_of_the_same_key_only(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    old = save(store, created=T0)
    other = save(store, k=key(exposure_ms=20.0), created=T0 + datetime.timedelta(minutes=1))
    new = save(store, created=T0 + datetime.timedelta(minutes=2))
    assert store.active_ids() == [other.id, new.id]
    assert old.id not in store.active_ids()
    assert store.load(old.id).folder == store.history_folder / old.id           # kept in history/, not lost
    assert [r.id for r in store.references()] == [new.id, other.id]            # the folder: active ones only
    store.deactivate(other.id)
    assert store.active_ids() == [new.id] and [r.id for r in store.references()] == [new.id]


def test_find_picks_the_matching_reference_and_explains_the_others(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    ten_ms = save(store, created=T0)
    twenty_ms = save(store, k=key(exposure_ms=20.0), created=T0 + datetime.timedelta(minutes=1))
    now = T0 + datetime.timedelta(hours=1)
    match = store.find(key(speed_um_s=3000.0), scan_temperature_c=25.5, now=now)
    assert match.ok and match.reference.id == ten_ms.id
    assert match.rejected == {twenty_ms.id: ("exposure: scan 10 ms, reference 20 ms",)}
    none = store.find(key(gain=1.0), scan_temperature_c=25.0, now=now)
    assert not none.ok and set(none.rejected) == {ten_ms.id, twenty_ms.id}
    assert none.reason() == ten_ms.id + " not applied: gain: scan 1, reference 100"     # the closest one


def test_age_and_temperature_limits(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    ref = save(store, created=T0, temperature=25.0)
    k = key()
    assert reference_problems(ref, k, scan_temperature_c=26.9, now=T0 + datetime.timedelta(hours=3.9)) == []
    assert reference_problems(ref, k, scan_temperature_c=25.0, now=T0 + datetime.timedelta(hours=4.5)) == [
        "reference is 4.5 h old (limit 4 h)"]
    assert reference_problems(ref, k, scan_temperature_c=25.0, now=T0 - datetime.timedelta(minutes=10)) == [
        "reference was scanned 10 min after this scan"]
    assert reference_problems(ref, k, scan_temperature_c=27.5, now=T0) == [
        "sensor temperature: scan 27.5 C, reference 25.0 C (tolerance 2 C)"]
    assert reference_problems(ref, k, scan_temperature_c=None, now=T0) == [
        "sensor temperature: scan unknown, reference 25 C"]
    assert reference_problems(ref, k, scan_temperature_c=40.0, now=T0 + datetime.timedelta(days=3),
                              max_age_h=None, temperature_tolerance_c=None) == []
    no_sensor = save(store, temperature=None, activate=False)
    assert reference_problems(no_sensor, k, scan_temperature_c=None, now=T0) == []


def test_the_age_counts_from_the_reference_scan_not_from_saving(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    # Spectralon scanned yesterday, reopened from its file and saved today: not fresh
    stale = save(store, created=T0, acquired_at="2026-11-03T10:00:00+07:00")
    assert stale.acquired_at == "2026-11-03T10:00:00+07:00" and stale.created_at == "2026-11-04T10:00:00+07:00"
    assert reference_problems(stale, key(), scan_temperature_c=25.0, now=T0 + datetime.timedelta(hours=1)) == [
        "reference is 25.0 h old (limit 4 h)"]
    # Spectralon at 10:00 (UTC header time), sample at 10:10, reference saved at 10:20: the sample may use it
    late = save(store, created=T0 + datetime.timedelta(minutes=20), acquired_at="2026-11-04T03:00:00Z",
                activate=False)
    assert reference_problems(late, key(), scan_temperature_c=25.0, now=T0 + datetime.timedelta(minutes=10)) == []


@pytest.mark.parametrize("bad,match", [
    ({"k": key(dark_corrected=False)}, "dark subtraction was off"),
    ({"k": key(lines=L + 1)}, "do not fit the key"),
])
def test_an_unusable_reference_is_refused_and_leaves_nothing_behind(tmp_path, bad, match):
    store = RadiometricReferenceStore(tmp_path / "radiometric")
    with pytest.raises(ValueError, match=match):
        save(store, **bad)
    folder = tmp_path / "radiometric"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_bad_factors_mask_or_info_are_refused(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    good = dict(reflectance_profile=str(TABLE), avg_window_size=3, mask=roi(), created_at=T0)
    with pytest.raises(ValueError, match="finite positive"):
        store.save(np.full((L, B), np.nan, np.float32), key(), **good)
    with pytest.raises(ValueError, match="finite positive"):
        store.save(np.full((L, B), -1.0, np.float32), key(), **good)
    with pytest.raises(ValueError, match="ROI mask"):
        store.save(np.ones((L, B), np.float32), key(), **{**good, "mask": np.zeros((L, S), bool)})
    with pytest.raises(TypeError):
        store.save(np.ones((L, B), np.float32), key(), info={"bad": object()}, **good)
    assert list(tmp_path.iterdir()) == []


def test_a_failure_while_writing_removes_the_partial_folder(tmp_path, monkeypatch):
    store = RadiometricReferenceStore(tmp_path)
    import modules.radiometric.reference as reference

    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(reference.np, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        save(store)
    assert list(tmp_path.iterdir()) == []


def test_broken_files_do_not_break_the_store(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    ref = save(store)
    (tmp_path / "ref_20261104_090000").mkdir()                     # no reference.json
    (tmp_path / "ref_20261104_090000" / "reference.json").write_text("{not json")
    assert [r.id for r in store.references()] == [ref.id]
    (tmp_path / "active.json").write_text(json.dumps({"format_version": 1,
                                                      "active": ["../../evil", "ref_20261104_090000", ref.id]}))
    assert store.active_ids() == ["ref_20261104_090000", ref.id]   # the traversal id is dropped
    match = store.find(key(), scan_temperature_c=25.0, now=T0)
    assert match.reference.id == ref.id and "ref_20261104_090000" in match.rejected
    with pytest.raises(ValueError, match="not a radiometric reference id"):
        store.load("../../evil")
    (tmp_path / "active.json").write_text("garbage")
    assert store.active_ids() == [] and not store.find(key(), now=T0).ok


def test_factors_changed_on_disk_are_refused(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    ref = save(store)
    np.save(ref.folder / "factors.npy", np.ones((L - 1, B), np.float32))
    with pytest.raises(ValueError, match="do not match its key"):
        ref.factors()
    match = store.find(key(), scan_temperature_c=25.0, now=T0)
    assert not match.ok and match.rejected[ref.id][0].startswith("cannot be read: factors")


@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_find_does_not_offer_a_reference_without_its_factors(tmp_path, damage):
    store = RadiometricReferenceStore(tmp_path)
    older = save(store, created=T0, activate=False)
    newer = save(store, created=T0 + datetime.timedelta(minutes=1))
    store.activate(older.id)                       # same key: replaces newer ...
    store._write_active([older.id, newer.id])      # ... so list both by hand
    path = newer.files / "factors.npy"            # (activating older moved newer to history/)
    path.unlink() if damage == "missing" else path.write_bytes(b"")
    match = store.find(key(), scan_temperature_c=25.0, now=T0 + datetime.timedelta(minutes=5))
    assert match.ok and match.reference.id == older.id
    assert match.rejected[newer.id][0].startswith("cannot be read: factors")


@pytest.mark.parametrize("edit", [
    {"created_at": "04/11/2026 10:01"},            # not ISO: used to break sorting for every reference
    {"roi": [0, 11]},
    {"roi": {"span": [3]}},
    {"key": "poa"},
    {"format_version": 2},                         # a newer app version
])
def test_one_malformed_reference_does_not_stop_the_others(tmp_path, edit):
    store = RadiometricReferenceStore(tmp_path)
    bad = save(store, k=key(exposure_ms=20.0), created=T0)
    good = save(store, created=T0 + datetime.timedelta(minutes=1))
    data = json.loads((bad.folder / "reference.json").read_text())
    data.update(edit)
    (bad.folder / "reference.json").write_text(json.dumps(data))
    assert [r.id for r in store.references()] == [good.id]
    assert [r.id for r in store.active()] == [good.id]
    match = store.find(key(), scan_temperature_c=25.0, now=T0 + datetime.timedelta(hours=1))
    assert match.reference.id == good.id and match.rejected[bad.id][0].startswith("cannot be read")
    with pytest.raises(ValueError):
        store.load(bad.id)


def test_activation_keeps_other_references_it_cannot_read_now(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    bin1 = save(store, k=key(camera_bin=1), created=T0)
    data = json.loads((bin1.folder / "reference.json").read_text())
    (bin1.folder / "reference.json").write_text(json.dumps({**data, "format_version": 2}))
    bin2 = save(store, created=T0 + datetime.timedelta(minutes=1))
    assert store.active_ids() == [bin1.id, bin2.id]


def test_a_corrupt_active_list_is_not_overwritten(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    ref = save(store, activate=False)
    (tmp_path / "active.json").write_text("{broken")
    with pytest.raises(ValueError, match="fix or delete it"):
        store.activate(ref.id)
    with pytest.raises(ValueError, match="fix or delete it"):
        store.deactivate(ref.id)
    assert (tmp_path / "active.json").read_text() == "{broken"
    assert store.active_ids() == []                # reading still works: nothing active


def test_a_copied_reference_folder_is_refused(tmp_path):
    import shutil
    store = RadiometricReferenceStore(tmp_path)
    ref = save(store)
    shutil.copytree(ref.folder, tmp_path / "ref_20261104_100500")
    with pytest.raises(ValueError, match="not its folder"):
        store.load("ref_20261104_100500")
    with pytest.raises(ValueError, match="not its folder"):
        store.activate("ref_20261104_100500")
    assert store.active_ids() == [ref.id] and [r.id for r in store.references()] == [ref.id]


def test_the_reason_names_a_fixable_reference_before_an_unreadable_one(tmp_path):
    store = RadiometricReferenceStore(tmp_path)
    broken = save(store, k=key(exposure_ms=20.0), created=T0)
    (broken.folder / "reference.json").write_text("{not json")
    old = save(store, created=T0 + datetime.timedelta(minutes=1))
    match = store.find(key(), scan_temperature_c=25.0, now=T0 + datetime.timedelta(hours=4.5))
    assert match.reason() == f"{old.id} not applied: reference is 4.5 h old (limit 4 h)"


def test_camera_profile_has_a_radiometric_folder():
    profile = CameraProfile.for_camera("camera_profiles", "POA", "Apollo-M MAX", "CAMP7161")
    assert profile.radiometric_folder.as_posix() == "camera_profiles/poa/Apollo-M_MAX_CAMP7161/radiometric"
