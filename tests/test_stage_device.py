"""The stage opens the configured device (stage_device), else libximc's enumeration, else on
Linux a /dev/serial/by-id link naming XIMC (libximc enumerates only through /dev/ximc udev
links, which the Orin does not have)."""
from unittest.mock import MagicMock

import pytest

pytest.importorskip("libximc.highlevel")
import modules.stage.smc1 as smc1  # noqa: E402
from modules.stage.sequence import StageSequence  # noqa: E402

BY_ID = "/dev/serial/by-id/usb-XIMC_XIMC_Motor_Controller_00004A2B-if00"


@pytest.fixture
def fake_ximc(monkeypatch):
    fake = MagicMock()
    fake.enumerate_devices.return_value = []
    monkeypatch.setattr(smc1, "ximc", fake)
    return fake


def serial_links(monkeypatch, by_id=(), acm=()):
    monkeypatch.setattr(smc1.glob, "glob",
                        lambda pattern: list(by_id) if "by-id" in pattern else list(acm))


def test_a_configured_device_wins_and_paths_become_uris(fake_ximc):
    assert smc1._find_device_uri(BY_ID) == "xi-com:" + BY_ID
    assert smc1._find_device_uri(" xi-com:/dev/ttyACM0 ") == "xi-com:/dev/ttyACM0"
    fake_ximc.enumerate_devices.assert_not_called()


def test_without_a_device_enumeration_then_a_ximc_by_id_link(fake_ximc, monkeypatch):
    fake_ximc.enumerate_devices.return_value = [{"uri": r"xi-com:\\.\COM3"}]
    assert smc1._find_device_uri("") == r"xi-com:\\.\COM3"           # Windows, as before
    fake_ximc.enumerate_devices.return_value = []
    serial_links(monkeypatch, by_id=["/dev/serial/by-id/usb-FTDI_cable-if00", BY_ID])
    assert smc1._find_device_uri("") == "xi-com:" + BY_ID             # the Orin


def test_nothing_found_lists_the_serial_devices(fake_ximc, monkeypatch):
    serial_links(monkeypatch, acm=["/dev/ttyACM0", "/dev/ttyACM1"])
    with pytest.raises(RuntimeError, match=r"stage_device.*/dev/ttyACM0, /dev/ttyACM1"):
        smc1._find_device_uri("")


def test_the_driver_opens_its_device(fake_ximc):
    stage = smc1.Stage8SMC1Linear(device=BY_ID)
    stage.open()
    fake_ximc.Axis.assert_called_once_with("xi-com:" + BY_ID)
    stage.close()


def test_the_sequence_hands_its_device_to_the_default_driver(monkeypatch):
    made = []

    class Driver:
        def __init__(self, **kwargs): made.append(kwargs)
        def open(self): pass
        def close(self): pass
        def set_speed(self, v): pass
        def set_speed_mm_s(self, v): pass
        def set_position(self, *a): pass
        def move_le_motor_mm(self, v): pass

    monkeypatch.setattr(smc1, "Stage8SMC1Linear", Driver)
    seq = StageSequence("linear")
    seq.device = BY_ID
    seq.run()
    assert made == [{"device": BY_ID}] and seq.completed
    StageSequence("linear").run()                               # no stage_device: called as before
    assert made[1] == {}
