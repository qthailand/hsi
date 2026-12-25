"""Contract every camera backend must satisfy, run against simulated vendor SDKs.

POA, XIMEA and GenICam are driven through small fake SDKs, so the *same* assertions
check that all three behave identically from the application's point of view
(see ``modules/camera/README.md`` for how to add a backend and run this suite on it).
"""
import contextlib
import importlib
import os
import signal
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

from modules.camera import AbstractCameraBackend, create_backend

SENSOR_W, SENSOR_H = 640, 480


# ───────────────────────────── fake POA ─────────────────────────────

@pytest.fixture
def poa(monkeypatch):
    from modules.camera.poa import pyPOACamera as sdk
    state = SimpleNamespace(bin=1, counter=0, size=(SENSOR_W, SENSOR_H))
    ok = sdk.POAErrors.POA_OK
    props = SimpleNamespace(cameraID=0, bitDepth=12, pixelSize=3.75, bins=[1, 2, 4],
                            maxWidth=SENSOR_W, maxHeight=SENSOR_H)
    attrs = {sdk.POAConfig.POA_EXPOSURE: SimpleNamespace(minValue=10, maxValue=2_000_000),
             sdk.POAConfig.POA_GAIN: SimpleNamespace(minValue=0, maxValue=300)}
    def size():
        return state.size

    def set_bin(camera_id, b):
        # real SDK quirk: the previous ROI is kept, rescaled to the new bin and 4-aligned
        width = state.size[0] * state.bin // b // 4 * 4
        height = state.size[1] * state.bin // b // 2 * 2
        if b < state.bin:                  # shrinking the bin loses a little alignment each time
            width -= 4
        state.bin, state.size = b, (max(width, 8), max(height, 8))
        return ok

    def set_size(camera_id, width, height):
        state.size = (width // 4 * 4, height // 2 * 2)
        return ok
    def convert(buf, h, w, f):
        state.counter += 1
        return np.full((h, w), state.counter % 4000, np.uint16)

    fakes = dict(
        GetCameraCount=lambda: 1,
        GetCameraProperties=lambda i: (ok, props),
        OpenCamera=lambda i: ok, InitCamera=lambda i: ok, CloseCamera=lambda i: ok,
        GetConfigAttributesByConfigID=lambda i, c: (ok, attrs[c]),
        SetGain=lambda *a: ok, SetExp=lambda *a: ok, SetConfig=lambda *a: ok, SetImageFormat=lambda *a: ok,
        SetImageBin=set_bin, SetImageSize=set_size,
        GetImageSize=lambda i: (ok, *size()),
        GetImageFormat=lambda i: (ok, sdk.POAImgFormat.POA_RAW16),
        ImageCalcSize=lambda h, w, f: h * w * 2,
        StartExposure=lambda *a: ok, StopExposure=lambda i: ok,
        ImageReady=lambda i: (ok, True),
        GetImageData=lambda i, buf, t: ok,
        ImageDataConvert=convert,
        GetDroppedImagesCount=lambda i: (ok, 0), GetCameraTEMP=lambda i: (ok, 31.5),
        GetErrorString=lambda e: str(e),
    )
    for name, fake in fakes.items():
        monkeypatch.setattr(sdk, name, fake)
    from modules.camera.poa_camera import POACameraBackend
    yield lambda: POACameraBackend(gain=1, exposure_ms=1)


# ───────────────────────────── fake XIMEA ─────────────────────────────

class _XiImage:
    def __init__(self):
        self.width = self.height = 0
        self._data = None

    def get_image_data_numpy(self):
        return self._data


class _XiCamera:
    def __init__(self, dev=0):
        self.dwn, self.n, self.acq, self.dtype = 1, 0, False, 'XI_BINNING'

    def open_device(self): pass
    def close_device(self): pass
    def set_imgdataformat(self, f): pass
    def get_sensor_bit_depth(self): return 'XI_BPP_10'       # xiAPI returns enum names, not ints
    def get_image_data_bit_depth(self): return 'XI_BPP_10'
    def get_pixel_size(self): return 3.45
    def get_width(self): return SENSOR_W // self.dwn
    def get_height(self): return SENSOR_H // self.dwn
    def get_exposure_minimum(self): return 15
    def get_exposure_maximum(self): return 1_000_000
    def get_gain_minimum(self): return 0.0
    def get_gain_maximum(self): return 18.0
    def get_downsampling_type(self): return self.dtype
    def set_downsampling_type(self, t): self.dtype = t
    def get_downsampling_minimum(self): return 'XI_DWN_1x1'
    def get_downsampling_maximum(self): return 'XI_DWN_2x2'
    def get_downsampling(self): return 'XI_DWN_%dx%d' % (self.dwn, self.dwn)
    def set_downsampling(self, d): self.dwn = int(d.split('_')[-1].split('x')[0])
    def set_gain(self, g): pass
    def set_exposure(self, e): pass
    def start_acquisition(self): self.acq = True
    def stop_acquisition(self): self.acq = False
    def get_chip_temp(self): return 40.0

    def get_image(self, image, timeout):
        assert self.acq, 'acquisition not started'
        self.n += 1
        h, w = SENSOR_H // self.dwn, SENSOR_W // self.dwn
        image.height, image.width = h, w
        image._data = np.full(h * w, self.n % 4000, np.uint16)   # SDK buffer reused between frames


@pytest.fixture
def ximea(monkeypatch):
    package = types.ModuleType('modules.camera.ximea'); package.__path__ = []
    sdk = types.ModuleType('modules.camera.ximea.xiapi'); sdk.Camera, sdk.Image = _XiCamera, _XiImage
    package.xiapi = sdk
    monkeypatch.setitem(sys.modules, 'modules.camera.ximea', package)
    monkeypatch.setitem(sys.modules, 'modules.camera.ximea.xiapi', sdk)
    monkeypatch.delitem(sys.modules, 'modules.camera.ximea_camera', raising=False)
    cls = importlib.import_module('modules.camera.ximea_camera').XIMEACameraBackend
    yield lambda: cls(camera_id=0, gain=1, exposure_ms=1)
    sys.modules.pop('modules.camera.ximea_camera', None)


# ───────────────────────────── fake GenICam ─────────────────────────────

class _Node:
    def __init__(self, cam, name, value, mn=None, mx=None, inc=1):
        self.cam, self.name, self._v, self.min, self._max, self.inc = cam, name, value, mn, mx, inc

    @property
    def max(self): return self._max() if callable(self._max) else self._max

    @property
    def value(self): return self._v

    @value.setter
    def value(self, v):
        self.cam.write(self.name, v)
        self._v = v

    def execute(self): pass


class _NodeMap:
    def __init__(self):
        self.bin = 1
        n = {}
        for name in ('BinningHorizontal', 'BinningVertical'):
            n[name] = _Node(self, name, 1, 1, 2)
        n['Width'] = _Node(self, 'Width', SENSOR_W, 8, lambda: SENSOR_W // self.bin)
        n['Height'] = _Node(self, 'Height', SENSOR_H, 8, lambda: SENSOR_H // self.bin)
        n['PixelFormat'] = _Node(self, 'PixelFormat', 'Mono12')
        n['ExposureTime'] = _Node(self, 'ExposureTime', 1000.0, 10.0, 1_000_000.0)
        n['Gain'] = _Node(self, 'Gain', 0.0, 0.0, 24.0)
        n['ExposureAuto'] = _Node(self, 'ExposureAuto', 'Off')
        n['AcquisitionMode'] = _Node(self, 'AcquisitionMode', 'Continuous')
        n['TriggerMode'] = _Node(self, 'TriggerMode', 'Off')
        n['DeviceTemperature'] = _Node(self, 'DeviceTemperature', 36.0)
        self.n = n

    def write(self, name, value):
        if name.startswith('Binning'):
            self.bin = int(value)
            for k in ('Width', 'Height'):
                self.n[k]._v = self.n[k].max

    def __getattr__(self, name):
        if name in ('n', 'bin'):
            raise AttributeError(name)
        try:
            return self.n[name]
        except KeyError:
            raise AttributeError(name)


class _Buffer:
    def __init__(self, h, w, value, data_format='Mono12'):
        dtype = np.uint8 if data_format == 'Mono8' else np.uint16
        component = SimpleNamespace(height=h, width=w, data=np.full(h * w, value, dtype), data_format=data_format)
        self.payload = SimpleNamespace(components=[component])
        self.is_incomplete = False

    def __enter__(self): return self
    def __exit__(self, *exc): return False


def _mono12packed(values):
    """GigE Vision Mono12Packed bytes of 12-bit ``values`` (h, w): b0 = p0[11:4], b1 = p1[3:0] << 4 | p0[3:0], b2 = p1[11:4]."""
    p0, p1 = values[:, 0::2].astype(np.uint16), values[:, 1::2].astype(np.uint16)
    packed = np.empty((values.shape[0], values.shape[1] // 2, 3), np.uint8)
    packed[..., 0], packed[..., 1], packed[..., 2] = p0 >> 4, ((p1 & 0xF) << 4) | (p0 & 0xF), p1 >> 4
    return packed.tobytes()


class _RawBuffer:
    """What harvesters' ``fetch(is_raw=True)`` returns: a GenTL buffer (here Mono12Packed only)."""
    def __init__(self, acquirer, values):
        self.parent, self.frame_id = acquirer, acquirer.count
        self.height, self.width = values.shape
        self.raw_buffer = _mono12packed(values)


class _Acquirer:
    def __init__(self):
        self.nodes, self.count, self.running = _NodeMap(), 0, False
        self.remote_device = SimpleNamespace(node_map=self.nodes)
        self.queued = 0

    def start(self): self.running = True
    def stop(self): self.running = False
    def destroy(self): pass

    def queue_buffer(self, raw): self.queued += 1

    def fetch(self, timeout=0, is_raw=False):
        assert self.running, 'acquisition not started'
        self.last_timeout = timeout
        self.count += 1
        value = getattr(self, 'fixed_value', None)
        h, w = self.nodes.n['Height'].value, self.nodes.n['Width'].value
        if is_raw:                                  # a varied 12-bit pattern, kept for the test to compare
            y, x = np.mgrid[0:h, 0:w]
            self.last_values = ((y * 7 + x * 13 + self.count) % 4096).astype(np.uint16)
            return _RawBuffer(self, self.last_values)
        return _Buffer(h, w, self.count % 255 if value is None else value, self.nodes.n['PixelFormat'].value)


class _Harvester:
    def __init__(self):
        self.device_info_list = [object()]

    def add_file(self, path): pass
    def update(self): pass
    def create(self, index): return _Acquirer()
    def reset(self): pass


@pytest.fixture
def genicam(monkeypatch):
    harvesters = types.ModuleType('harvesters'); core = types.ModuleType('harvesters.core'); core.Harvester = _Harvester
    monkeypatch.setitem(sys.modules, 'harvesters', harvesters)
    monkeypatch.setitem(sys.modules, 'harvesters.core', core)
    monkeypatch.delitem(sys.modules, 'modules.camera.genicam', raising=False)
    cls = importlib.import_module('modules.camera.genicam').GenICamBackend
    yield lambda: cls(camera_index=0, gain=1, exposure_ms=1, cti_path='fake.cti', default_bin=1)
    sys.modules.pop('modules.camera.genicam', None)


# ───────────────────────────── the contract ─────────────────────────────

@pytest.fixture(params=['poa', 'ximea', 'genicam'])
def backend(request):
    factory = request.getfixturevalue(request.param)
    camera = factory()
    yield camera
    with contextlib.suppress(Exception):
        camera.close()


def test_implements_the_abstract_contract(backend):
    assert isinstance(backend, AbstractCameraBackend)
    assert not type(backend).__abstractmethods__
    # corrections come from the shared pipeline, never from a backend override
    assert type(backend).read_frame is AbstractCameraBackend.read_frame


def test_open_reports_geometry_ranges_and_bins(backend):
    backend.open()
    info = backend.info
    assert (info.width, info.height) == (SENSOR_W // backend.current_bin, SENSOR_H // backend.current_bin)
    assert 8 <= info.bit_depth <= 16
    bins = backend.get_bins()
    assert bins and all(isinstance(b, int) for b in bins) and backend.current_bin in bins
    for low, high in (backend.gain_range, backend.exposure_range_us):
        assert low < high


def test_raw_frames_are_uint16_matching_info_and_owned(backend):
    backend.open(); backend.start_stream()
    first = backend.read_frame_raw(timeout_ms=100)
    assert first.dtype == np.uint16 and first.shape == (backend.info.height, backend.info.width)
    snapshot = first.copy()
    second = backend.read_frame_raw(timeout_ms=100)
    np.testing.assert_array_equal(first, snapshot)          # next frame must not overwrite the previous one
    assert second.shape == first.shape


def test_bin_change_updates_info_and_frames(backend):
    backend.open()
    target = [b for b in backend.get_bins() if b != backend.current_bin][0]
    backend.start_stream(); backend.stop_stream()
    backend.set_bin(target)
    assert backend.current_bin == target
    assert (backend.info.width, backend.info.height) == (SENSOR_W // target, SENSOR_H // target)
    backend.start_stream()
    assert backend.read_frame_raw(timeout_ms=100).shape == (SENSOR_H // target, SENSOR_W // target)


def test_returning_to_a_bin_gives_the_same_frame_size(backend):
    """Frame geometry is a function of the bin only: dark/Smile/wavelength files depend on it."""
    backend.open()
    seen = {}
    for b in list(backend.get_bins()) * 2 + [backend.current_bin]:
        backend.stop_stream(); backend.set_bin(b); backend.start_stream()
        size = (backend.info.width, backend.info.height)
        assert seen.setdefault(b, size) == size, "bin %d changed size from %s to %s" % (b, seen[b], size)
        assert backend.read_frame_raw(timeout_ms=100).shape == (size[1], size[0])


def test_unsupported_bin_is_a_value_error(backend):
    backend.open()
    with pytest.raises(ValueError):
        backend.set_bin(97)


def test_params_dark_pipeline_and_diagnostics(backend):
    backend.open(); backend.start_stream()
    low, high = backend.gain_range
    backend.stop_stream(); backend.set_params((low + high) / 2, 5); backend.start_stream()
    shape = (backend.info.height, backend.info.width)
    backend.set_dark_reference(np.zeros(shape, np.uint16), None)
    assert backend.read_frame(timeout_ms=100).shape == shape      # shared dark/hot-pixel path
    assert isinstance(backend.get_temperature(), float)
    assert isinstance(backend.dropped_images_count(), int)


def test_stop_event_interrupts_reads_and_close_is_idempotent(backend):
    backend.open(); backend.start_stream()
    event = threading.Event(); backend.set_stop_event(event); event.set()
    assert backend.read_frame_raw(timeout_ms=100) is None
    backend.close(); backend.close()


def test_factory_builds_each_backend(poa, ximea, genicam):
    config = SimpleNamespace(camera_backend='x', camera_index=0, cti_path='fake.cti',
                             default_gain=1, default_exposure_ms=1, default_bin=1)
    for name, class_name in (('poa', 'POACameraBackend'), ('XIMEA', 'XIMEACameraBackend'), ('genicam', 'GenICamBackend')):
        config.camera_backend = name
        assert type(create_backend(config)).__name__ == class_name
    config.camera_backend = 'nonsense'
    with pytest.raises(ValueError, match='nonsense'):
        create_backend(config)


def test_genicam_retries_acquisition_start_while_the_camera_is_busy(genicam, monkeypatch):
    camera = genicam()
    camera.open()
    monkeypatch.setattr(type(camera), 'START_RETRY_DELAYS', (0.0, 0.0, 0.0))
    original_start, calls = camera._ia.start, []

    def flaky_start():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError('GenTL exception: GC_ERR_IO')
        original_start()

    camera._ia.start = flaky_start
    camera.start_stream()
    assert len(calls) == 3 and camera.read_frame_raw(timeout_ms=100) is not None
    camera.stop_stream()
    camera._ia.start = lambda: (_ for _ in ()).throw(RuntimeError('GC_ERR_IO'))
    with pytest.raises(RuntimeError, match='GC_ERR_IO'):
        camera.start_stream()
    camera.close()


@pytest.mark.parametrize('fmt,sensor,value,expected,bit_depth', [
    ('Mono8', 'SensorBpp8', 200, 200, 8),              # 8-bit: values unchanged, bit_depth 8
    ('Mono10', 'SensorBpp10', 1000, 1000 << 6, 16),    # 10-bit scaled to 16-bit
    ('Mono12', 'SensorBpp10', 4000, 4000 << 4, 16),    # Mono12: the original behaviour
    ('Mono12p', 'SensorBpp12', 4000, 4000 << 4, 16),
    ('Mono16', 'SensorBpp10', 1000, 1000 << 6, 16),    # 16-bit container: the sensor depth decides
    ('Mono16', 'SensorBpp8', 200, 200, 8),
    ('Mono16', None, 60000, 60000, 16),                # true 16-bit: unchanged
])
def test_genicam_output_follows_the_pixel_format(genicam, fmt, sensor, value, expected, bit_depth):
    camera = genicam()
    camera.open()
    camera._nm.n['PixelFormat']._v = fmt
    if sensor is not None:
        camera._nm.n['SensorPixelSize'] = _Node(camera._nm, 'SensorPixelSize', sensor)
    camera._refresh_info()
    assert camera.info.bit_depth == bit_depth
    camera._ia.fixed_value = value
    camera.start_stream()
    frame = camera.read_frame_raw(timeout_ms=100)
    assert frame.dtype == np.uint16 and int(frame[0, 0]) == expected
    camera.close()


def test_genicam_writes_the_configured_sensor_pixel_size(genicam, monkeypatch):
    from modules.camera.genicam import GenICamBackend
    written = []
    monkeypatch.setattr(GenICamBackend, '_set_node_value', lambda self, name, value: written.append((name, value)))
    camera = GenICamBackend(camera_index=0, gain=1, exposure_ms=1, cti_path='fake.cti', default_bin=1, sensor_pixel_size=8)
    camera.open()
    assert ('SensorPixelSize', 'SensorBpp8') in written
    camera.close()
    with pytest.raises(ValueError):
        GenICamBackend(sensor_pixel_size=9)


def test_pixel_format_bits():
    from modules.camera.genicam import pixel_format_bits
    assert [pixel_format_bits(n) for n in ('Mono8', 'Mono10Packed', 'Mono12p', 'BayerRG12', 'Bpp16', 'Unknown', None)] == \
        [8, 10, 12, 12, 16, None, None]


@pytest.mark.parametrize('fmt,sensor,expected', [
    ('Mono12Packed', 'SensorBpp10', 10),               # fxo992: 10 real bits in a 12-bit container
    ('Mono12', None, 12),
    ('Mono8', 'SensorBpp10', 8),                       # the camera already cut it to 8 bits
])
def test_genicam_sensor_bit_depth_is_the_real_data_bits(genicam, fmt, sensor, expected):
    camera = genicam()
    camera.open()
    camera._nm.n['PixelFormat']._v = fmt
    if sensor is not None:
        camera._nm.n['SensorPixelSize'] = _Node(camera._nm, 'SensorPixelSize', sensor)
    camera._refresh_info()
    assert camera.sensor_bit_depth() == expected
    camera.close()


def test_poa_sensor_bit_depth_is_the_sdk_value_before_scaling(poa):
    camera = poa()
    camera.open()
    assert camera.info.bit_depth == 16 and camera.sensor_bit_depth() == 12
    camera.close()


def test_ximea_bit_depth_is_read_from_the_xiapi_enum_name(ximea):
    camera = ximea()
    camera.open()
    assert camera.info.bit_depth == 10 and camera.sensor_bit_depth() == 10
    assert camera.saturation_level() == 1023
    camera.close()


def test_genicam_fetch_timeout_is_passed_to_harvesters_in_seconds(genicam):
    camera = genicam()
    camera.open()
    camera.start_stream()
    assert camera.read_frame_raw(timeout_ms=100) is not None
    assert camera._ia.last_timeout == 0.1                     # harvesters' fetch(timeout) is in s
    camera.close()


def test_genicam_mono12packed_is_unpacked_from_the_raw_buffer(genicam):
    """fxo992: Mono12Packed is fetched raw and unpacked in one pass (harvesters' own expansion
    takes 7-10 ms per 1024 x 1280 frame and capped the reader below the camera's frame rate)."""
    camera = genicam()
    camera.open()
    camera._nm.n['PixelFormat']._v = 'Mono12Packed'
    camera._refresh_info()
    camera.start_stream()
    frame = camera.read_frame_raw(timeout_ms=100)
    np.testing.assert_array_equal(frame, camera._ia.last_values << 4)          # 12 bits -> 16-bit scale
    buffer = np.zeros(frame.shape, np.uint16)
    assert camera.read_frame_raw_into(lambda shape: buffer, timeout_ms=100) is buffer
    np.testing.assert_array_equal(buffer, camera._ia.last_values << 4)
    assert camera._ia.queued == 2                                               # each buffer back to the pool
    assert camera.last_frame_info[1] == 2 and camera.last_fetch_timing is not None
    assert camera._ia.last_timeout == 0.1
    camera.close()


# ───────────────────────────── GigE: close against reads of another thread ─────────────────────────────
# The status of the acquisition process (and the GUI's temperature in thread mode) is read on another thread than the one
# that closes the camera; a node read of a camera being destroyed is a native use-after-free (Orin, 2026-12-24).

class _Watched:
    """A node map that notes every node taken from it while ``when`` is set."""
    def __init__(self, nodes, when):
        self.nodes_, self.when, self.taken = nodes, when, []

    def __getattr__(self, name):
        if self.when.is_set():
            self.taken.append(name)
        return getattr(self.nodes_, name)


def _status(camera):
    return (camera.get_temperature(), camera.cooling_state(), camera.get_target_temperature(), camera.frame_rate(),
            camera.sensor_bit_depth(), camera.target_temperature_range())


def _camera_with_status_nodes(genicam):
    camera = genicam()
    camera.open()
    nodes = camera._nm
    nodes.n['AcquisitionFrameRate'] = _Node(nodes, 'AcquisitionFrameRate', 121.6)
    nodes.n['SensorTemperatureControlState'] = _Node(nodes, 'SensorTemperatureControlState', 'SensorTempStable')
    nodes.n['SensorTemperatureTarget'] = _Node(nodes, 'SensorTemperatureTarget', 20.0, -10.0, 30.0)
    nodes.n['SensorPixelSize'] = _Node(nodes, 'SensorPixelSize', 'SensorBpp10')
    camera._target_temp_node = 'SensorTemperatureTarget'            # what open() finds on a cooled camera
    camera._cooling_state_node = 'SensorTemperatureControlState'
    return camera


def test_genicam_takes_no_node_while_another_thread_closes_the_camera(genicam):
    camera = _camera_with_status_nodes(genicam)
    before = _status(camera)
    assert before == (36.0, 'Stable', 20.0, 121.6, 10, (-10.0, 30.0))
    destroying, release = threading.Event(), threading.Event()
    watched = camera._nm = _Watched(camera._nm, destroying)

    def slow_destroy():
        destroying.set()
        release.wait(10)

    camera._ia.destroy = slow_destroy
    closer = threading.Thread(target=camera.close)
    closer.start()
    try:
        assert destroying.wait(5)
        started = time.perf_counter()
        during = _status(camera)
        with pytest.raises(RuntimeError, match='closing'):
            camera.set_target_temperature(10.0)
        waited = time.perf_counter() - started
    finally:
        release.set()
        closer.join(10)
    assert watched.taken == []
    assert during == before            # the last readings, not "no such node": the host keeps them as the camera's state
    assert waited < 2.0                # a status read never waits for the close (the heartbeat thread makes them)
    assert camera.get_temperature() == -999.0 and camera.frame_rate() is None          # closed: as before


def test_genicam_close_waits_for_a_node_read_in_progress(genicam):
    camera = _camera_with_status_nodes(genicam)
    reading, release, destroyed = threading.Event(), threading.Event(), threading.Event()

    class SlowNode:
        @property
        def value(self):
            reading.set()
            release.wait(10)
            return 41.0

    camera._nm.n['DeviceTemperature'] = SlowNode()
    camera._ia.destroy = destroyed.set
    result = []
    reader = threading.Thread(target=lambda: result.append(camera.get_temperature()))
    closer = threading.Thread(target=camera.close)
    reader.start()
    try:
        assert reading.wait(5)
        closer.start()
        assert not destroyed.wait(0.3), 'the camera was destroyed under a node read'
    finally:
        release.set()
        reader.join(10)
        closer.join(10)
    assert destroyed.is_set() and result == [41.0]


def test_genicam_forgets_the_last_readings_when_it_opens_again(genicam):
    camera = _camera_with_status_nodes(genicam)
    assert camera.frame_rate() == 121.6 and camera.get_temperature() == 36.0
    camera.close()
    camera.open()                       # no status read before the next close: nothing of this session to serve
    destroying, release, during = threading.Event(), threading.Event(), []

    def slow_destroy():
        destroying.set()
        release.wait(10)

    camera._ia.destroy = slow_destroy
    closer = threading.Thread(target=camera.close)
    closer.start()
    try:
        assert destroying.wait(5)
        during = [camera.frame_rate(), camera.get_temperature()]
    finally:
        release.set()
        closer.join(10)
    assert during == [None, -999.0]     # not the 121.6 Hz and 36 C of the camera that was open before


# ───────────────────────────── GigE: settings against reads of another thread ─────────────────────────────
# genicam's bindings keep the GIL and the node map's own lock is held while it calls back into Python for the bytes, so two
# threads inside one node map can wait for each other for ever: the whole process stands still (Orin, "no heartbeat").

class _OneThread:
    """A node map that notes when a second thread enters while another is inside (each access is given time to overlap)."""
    def __init__(self, nodes):
        self.nodes_, self.inside, self.lock, self.overlaps, self.count = nodes, {}, threading.Lock(), [], 0

    @contextlib.contextmanager
    def visit(self, what):
        me = threading.get_ident()
        with self.lock:
            self.count += 1
            self.inside[me] = self.inside.get(me, 0) + 1
            if len(self.inside) > 1:
                self.overlaps.append(what)
        try:
            time.sleep(0.0005)
            yield
        finally:
            with self.lock:
                self.inside[me] -= 1
                if not self.inside[me]:
                    del self.inside[me]

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        with self.visit(name):
            return _OneThreadNode(self, name, getattr(self.nodes_, name))


class _OneThreadNode:
    def __init__(self, watch, name, node):
        self.__dict__.update(_watch=watch, _name=name, _node=node)

    def __getattr__(self, attribute):
        with self._watch.visit('%s.%s' % (self._name, attribute)):
            return getattr(self._node, attribute)

    def __setattr__(self, attribute, value):
        with self._watch.visit('%s.%s=' % (self._name, attribute)):
            setattr(self._node, attribute, value)


def _watch_threads(camera):
    """Every way the backend and harvesters reach the camera goes through one :class:`_OneThread`."""
    watch = camera._nm = _OneThread(camera._nm)
    acquirer = camera._ia
    for name in ('start', 'stop', 'destroy'):
        def call(real=getattr(acquirer, name), name=name):
            with watch.visit(name):
                time.sleep(0.002)
                real()
        setattr(acquirer, name, call)
    return watch


@contextlib.contextmanager
def _reading_status(camera, threads=2):
    """Threads that read the status without pause until the block ends (the heartbeat, the GUI)."""
    stop, errors, reads = threading.Event(), [], []

    def read():
        while not stop.is_set():
            try:
                reads.append(_status(camera))
            except Exception as exc:                                    # noqa: BLE001 - reported by the test
                errors.append(exc)
            time.sleep(0.0005)

    readers = [threading.Thread(target=read, daemon=True) for _ in range(threads)]
    for reader in readers:
        reader.start()
    try:
        yield reads
    finally:
        stop.set()
        for reader in readers:
            reader.join(20)
    assert not errors and reads and not any(reader.is_alive() for reader in readers)


def test_genicam_never_has_two_threads_in_the_camera(genicam):
    camera = _camera_with_status_nodes(genicam)
    camera._nm.n['TimestampLatch'] = _Node(camera._nm, 'TimestampLatch', 0)
    camera._nm.n['TimestampLatchValue'] = _Node(camera._nm, 'TimestampLatchValue', 1000)
    camera._tick_hz = 1e9
    camera._nm.n['PixelFormat']._v = 'Mono16'           # says nothing of the bits: they are read from SensorPixelSize
    watch = _watch_threads(camera)
    with _reading_status(camera) as reads:
        camera.start_stream()
        for i in range(6):
            camera.stop_stream()                        # what the engine does for a gain / exposure / bin change
            camera.set_params(gain=1 + i % 3, exposure_ms=2 + i)
            camera.set_bin(1 + i % 2)
            camera.start_stream()
            assert camera.frame_rate() == 121.6
            assert camera.camera_clock_offset_ns() is not None
            camera.set_target_temperature(10.0 + i)
            camera._bits_by_format = {}                 # first frame of a format: its bits are read from the camera
            assert camera.read_frame_raw(timeout_ms=100) is not None
            camera._info.height += 2                    # a frame of another size: the geometry is read again
            assert camera.read_frame_raw(timeout_ms=100) is not None
        served = len(reads)
        camera.close()
    assert watch.overlaps == []
    assert served > 0 and watch.count > 200


def test_genicam_status_stays_out_of_a_camera_being_opened(genicam):
    camera = genicam()
    opening, release, inside = threading.Event(), threading.Event(), []
    tune = camera._tune_gige

    def slow_tune():                                    # the node map is there, the settings are being written
        inside.append(camera._nm)
        camera._nm = _Watched(camera._nm, opening)
        opening.set()
        release.wait(10)
        inside.append(list(camera._nm.taken))
        camera._nm = inside[0]
        tune()

    camera._tune_gige = slow_tune
    opener = threading.Thread(target=camera.open)
    opener.start()
    try:
        assert opening.wait(5)
        during = (camera.get_temperature(), camera.frame_rate())
    finally:
        release.set()
        opener.join(10)
    assert during == (-999.0, None) and inside[1] == []
    assert camera.get_temperature() == 36.0
    camera.close()


def test_genicam_status_does_not_wait_for_a_setting(genicam):
    """The heartbeat thread reads the status: while a change runs it gets the last readings, at once."""
    camera = _camera_with_status_nodes(genicam)
    before = _status(camera)
    entered, release = threading.Event(), threading.Event()

    class SlowGain:
        min, max = 0.0, 24.0
        value = property(lambda self: 5.0, lambda self, v: (entered.set(), release.wait(10)))

    camera._nm.n['Gain'] = SlowGain()
    changer = threading.Thread(target=lambda: camera.set_params(gain=5, exposure_ms=3))
    changer.start()
    try:
        assert entered.wait(5)
        camera._nm.n['DeviceTemperature']._v = 40.0
        started = time.perf_counter()
        during = _status(camera)
        waited = time.perf_counter() - started
    finally:
        release.set()
        changer.join(10)
    assert during == before and waited < 0.5
    assert camera.get_temperature() == 40.0             # and the new one as soon as the change is over


def test_genicam_own_reading_after_a_change_is_not_an_old_one(genicam):
    """The engine takes the line rate from frame_rate() after a change: it waits for a status read in progress."""
    camera = _camera_with_status_nodes(genicam)
    assert camera.frame_rate() == 121.6
    reading, release = threading.Event(), threading.Event()

    class SlowNode:
        @property
        def value(self):
            reading.set()
            release.wait(10)
            return 41.0

    camera._nm.n['DeviceTemperature'] = SlowNode()
    camera._nm.n['AcquisitionFrameRate']._v = 60.0
    reader = threading.Thread(target=camera.get_temperature)
    reader.start()
    assert reading.wait(5)
    threading.Timer(0.8, release.set).start()           # longer than a status read of any other thread waits
    assert camera.frame_rate() == 60.0
    reader.join(10)


class _FrameTimer:
    """A camera whose AcquisitionFrameRate is a timer, as the fxo992's: a frame can only begin at a tick, and a tick that
    comes before the last exposure is over is lost. ``dynamic``: the node's maximum follows the exposure (other cameras)."""
    LIMIT, GAP_US = 121.6, 220.0

    def __init__(self, nodes, dynamic=False, exposure_us=1000.0, minimum=1.0):
        self.nodes, self.dynamic = nodes, dynamic
        nodes.n['ExposureTime']._v = exposure_us
        node = nodes.n['AcquisitionFrameRate'] = _Node(nodes, 'AcquisitionFrameRate', 30.0, minimum, self.maximum)
        write = nodes.write

        def checked(name, value):
            if name == 'AcquisitionFrameRate' and not node.min <= value <= node.max + 1e-6:
                raise ValueError('out of range: %s' % value)
            write(name, value)
            if name == 'ExposureTime' and self.dynamic:
                self.nodes.n[name]._v = value
                node._v = min(node._v, node.max)

        nodes.write = checked

    def needed_us(self):
        return self.nodes.n['ExposureTime'].value + self.GAP_US

    def maximum(self):
        return min(self.LIMIT, 1e6 / self.needed_us()) if self.dynamic else self.LIMIT

    def delivered(self):
        """Frames a second that really come."""
        tick = 1e6 / self.nodes.n['AcquisitionFrameRate'].value
        return 1e6 / (tick * max(1, int(np.ceil(self.needed_us() / tick - 1e-9))))


def _camera_with_timer(genicam, monkeypatch, **timer):
    camera, made = genicam(), []
    monkeypatch.setattr(camera, '_create_acquirer', lambda: made.append(_Acquirer()) or
                        setattr(made[0], 'timer', _FrameTimer(made[0].nodes, **timer)) or made[0])
    camera.open()
    return camera, made[0].timer


@pytest.mark.parametrize('dynamic', [False, True])
def test_genicam_frame_rate_follows_the_exposure(genicam, monkeypatch, dynamic):
    """Orin 2026-12-25: past 8 ms the fxo992 fell from 121.6 to 60.8 Hz, and still reported 121.6."""
    camera, timer = _camera_with_timer(genicam, monkeypatch, dynamic=dynamic)
    for exposure_ms, least in ((5, 121.6), (8, 121.6), (8.3, 115), (10, 97), (16, 61), (20, 49), (50, 19.8), (10, 97), (5, 121.6)):
        camera.set_params(gain=1, exposure_ms=exposure_ms)
        assert timer.nodes.n['ExposureTime'].value == exposure_ms * 1000.0
        assert timer.delivered() >= least - 1e-6, (exposure_ms, timer.delivered())
        assert camera.frame_rate() == pytest.approx(timer.delivered()), exposure_ms


@pytest.mark.parametrize('dynamic', [False, True])
def test_genicam_a_long_exposure_left_in_the_camera_does_not_limit_the_next_session(genicam, monkeypatch, dynamic):
    camera, timer = _camera_with_timer(genicam, monkeypatch, dynamic=dynamic, exposure_us=50_000.0)
    assert timer.nodes.n['ExposureTime'].value == 1000.0 and camera.frame_rate() == pytest.approx(121.6)


def test_genicam_frame_rate_stays_in_the_range_of_the_node(genicam, monkeypatch):
    camera, timer = _camera_with_timer(genicam, monkeypatch, minimum=5.0)
    camera.set_params(gain=1, exposure_ms=900)
    assert camera.frame_rate() == 5.0


def test_genicam_turns_the_rate_on_when_it_is_locked_while_off(genicam, monkeypatch, caplog):
    """open() switches AcquisitionFrameRateEnable off; some cameras then lock AcquisitionFrameRate."""
    camera, timer = _camera_with_timer(genicam, monkeypatch)
    nodes = timer.nodes
    nodes.n['AcquisitionFrameRateEnable'] = _Node(nodes, 'AcquisitionFrameRateEnable', False)
    write = nodes.write

    def locked(name, value):
        if name == 'AcquisitionFrameRate' and nodes.n['AcquisitionFrameRateEnable'].value is not True:
            raise RuntimeError('not writable')
        write(name, value)

    nodes.write = locked
    with caplog.at_level('WARNING'):
        camera.set_params(gain=1, exposure_ms=20)
    assert timer.delivered() == pytest.approx(camera.frame_rate()) and timer.delivered() > 49
    assert 'refused' not in caplog.text


def test_genicam_says_when_the_camera_refuses_the_frame_rate(genicam, monkeypatch, caplog):
    camera, timer = _camera_with_timer(genicam, monkeypatch)
    write = timer.nodes.write
    timer.nodes.write = lambda name, value: 1 / 0 if name == 'AcquisitionFrameRate' else write(name, value)
    with caplog.at_level('WARNING'):
        camera.set_params(gain=1, exposure_ms=20)
    assert timer.nodes.n['ExposureTime'].value == 20_000.0 and 'AcquisitionFrameRate' in caplog.text


def test_genicam_leaves_ctrl_c_to_the_application(genicam, monkeypatch):
    """harvesters installs a SIGINT handler that destroys the camera under the acquisition thread."""
    core = sys.modules['harvesters.core']
    create = core.Harvester.create

    def create_with_handler(self, index):
        signal.signal(signal.SIGINT, lambda *a: None)
        return create(self, index)

    monkeypatch.setattr(core.Harvester, 'create', create_with_handler)
    before = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # as the acquisition process has it
        camera = genicam()
        camera.open()
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        camera.close()
    finally:
        signal.signal(signal.SIGINT, before)


#: Run in a process of its own (it hangs for good when the backend lets two threads in): the real GenApi library, whose port
#: is Python as harvesters connects it, and the real backend. argv: number of changes, round trip in ms.
_REAL_LIBRARY = r"""
import ctypes, sys, threading, time, types
from genicam.genapi import AbstractPort, EAccessMode, NodeMap
from modules.camera.genicam import GenICamBackend
changes, trip = int(sys.argv[1]), int(sys.argv[2])
NAMES = ('DeviceTemperature', 'AcquisitionFrameRate', 'Gain', 'ExposureTime', 'Width', 'Height')
REG = ('<IntReg Name="%s"><Address>%d</Address><Length>4</Length><AccessMode>RW</AccessMode><pPort>Device</pPort>'
       '<Cachable>NoCache</Cachable><Sign>Unsigned</Sign><Endianess>LittleEndian</Endianess></IntReg>')
XML = ('<?xml version="1.0" encoding="utf-8"?><RegisterDescription ModelName="T" VendorName="T" StandardNameSpace="None" '
       'SchemaMajorVersion="1" SchemaMinorVersion="1" SchemaSubMinorVersion="0" MajorVersion="1" MinorVersion="0" '
       'SubMinorVersion="0" ToolTip="" ProductGuid="11111111-1111-1111-1111-111111111111" '
       'VersionGuid="11111111-1111-1111-1111-111111111112" xmlns="http://www.genicam.org/GenApi/Version_1_1" '
       'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><Category Name="Root" NameSpace="Standard">'
       + ''.join('<pFeature>%s</pFeature>' % n for n in NAMES) + '</Category>'
       + ''.join(REG % (n, 100 + 100 * i) for i, n in enumerate(NAMES))
       + '<Port Name="Device" NameSpace="Standard"/></RegisterDescription>')
if sys.platform == 'win32':                                  # PyDLL keeps the GIL, as the gentl binding does
    native = ctypes.PyDLL('kernel32').Sleep
else:
    native = lambda ms, usleep=ctypes.PyDLL(None).usleep: usleep(ms * 1000)

class Port(AbstractPort):
    def read(self, address, length):
        native(trip)
        return bytes([64, 0, 0, 0])[:length]
    def write(self, address, value):
        native(trip)
    def get_access_mode(self):
        return EAccessMode.RW

nodes = NodeMap(); nodes.load_xml_from_string(XML); port = Port(); nodes.connect(port, 'Device')
camera = GenICamBackend(cti_path='none')
camera._nm, camera._is_open = nodes, True
camera._ia = types.SimpleNamespace(start=lambda: nodes.Width.value, stop=lambda: nodes.Width.value, destroy=lambda: None)
ended, reads = threading.Event(), []
def status():
    while not ended.is_set():
        reads.append((camera.get_temperature(), camera.frame_rate()))
        time.sleep(0.002)
readers = [threading.Thread(target=status, daemon=True) for _ in range(2)]
[r.start() for r in readers]
camera.start_stream()
for i in range(changes):
    camera.stop_stream()
    camera.set_params(gain=5 + i % 3, exposure_ms=0.05)
    camera.start_stream()
    assert camera.frame_rate() == 64.0
    time.sleep(0.002)
ended.set()
[r.join() for r in readers]
camera.close()
print('CHANGES', changes, 'READS', len(reads), 'FRESH', sum(r == (64.0, 64.0) for r in reads), flush=True)
"""


def test_genicam_settings_and_status_with_the_real_genapi_library():
    pytest.importorskip('genicam.genapi', reason='needs the genicam package (installed with harvesters)')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root)
    try:
        run = subprocess.run([sys.executable, '-c', _REAL_LIBRARY, '25', '4'], cwd=root, env=env, capture_output=True,
                             text=True, timeout=40)
    except subprocess.TimeoutExpired:
        pytest.fail('the process stood still: two threads were inside the node map')
    assert run.returncode == 0, run.stderr[-2000:]
    words = run.stdout.split()
    assert words[:2] == ['CHANGES', '25'] and int(words[5]) > 0, run.stdout
