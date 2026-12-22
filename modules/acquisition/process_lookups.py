"""The calibration lookups of the acquisition process (Phase 2B.4).

In thread mode the Scan controller gives the engine three callables (``set_wavelength_lookup``,
``set_resolution_lookup``, ``set_smile_setting_check``) that read the calibration files stored for the camera's current
setting. A callable cannot cross the process boundary, but what it needs can: the files live in the camera's profile
folders (``config.camera_profile``, which the acquisition process derives from the open camera itself) and the setting is
read from the camera the process owns. So the process builds the same three callables on its own: the GUI never sends a
function, it only decides *which* camera is open.

The functions mirror ``ScanController._stored_wavelength`` / ``_stored_fwhm_nm`` / ``_smile_setting_problems`` and run on the
engine's worker thread, as in thread mode.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def install_lookups(engine, backend, config, store_factory: str = "") -> bool:
    """Give ``engine`` the stored-calibration lookups of ``config``'s camera profile. Returns whether wavelength and
    resolution lookups were installed (the Smile setting check always is).

    ``store_factory`` is ``"module:function"``: the application layer names the function that builds the calibration store
    from the config (``config:calibration_store``); this module may not import that layer itself."""
    from modules.contracts import CameraSetting

    def setting():
        info = backend.info
        inverted = getattr(engine, "_raw_inverted", getattr(config, "raw_inverted", False))
        return CameraSetting(str(config.camera_backend).lower(), int(config.camera_index), int(backend.current_bin),
                             bool(inverted), (int(info.height), int(info.width)))

    engine.set_smile_setting_check(lambda saved: setting().mismatch(CameraSetting.from_dict(saved)))
    if (not store_factory or getattr(config, "_config_store", None) is None
            or getattr(config, "camera_profile", None) is None):
        logger.info("no calibration store in the acquisition process: wavelength and resolution lookups off")
        return False
    import importlib
    module, _, name = store_factory.partition(":")
    store = getattr(importlib.import_module(module), name)(config)

    def stored_wavelength():
        current = setting()
        stored = store.load_wavelength(current)
        if stored is None:
            raise LookupError(f"no {store.wavelength_path(current)}")
        if not stored.ok:
            raise LookupError(f"{stored.path} is for another setting: {'; '.join(stored.problems)}")
        return stored

    def stored_fwhm_nm():
        current = setting()
        stored = store.load_resolution(current)
        if stored is None:
            raise LookupError(f"no {store.resolution_path(current)}")
        if not stored.ok:
            raise LookupError(f"{stored.path} is for another setting: {'; '.join(stored.problems)}")
        return stored.fwhm_nm

    engine.set_wavelength_lookup(stored_wavelength)
    engine.set_resolution_lookup(stored_fwhm_nm)
    return True


__all__ = ["install_lookups"]
