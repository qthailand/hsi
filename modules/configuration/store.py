"""Split configuration and the startup (default) wavelength profile.

app.json is published last. Paths are resolved against the project directory. Missing files
are recreated from defaults by :meth:`ConfigStore.repair_missing` (unreadable ones are never
overwritten).

Layout (project root = parent of the settings directory)::

    config/app.json                      manifest: format_version, sections, wavelength_base, active_wavelength
    config/<section>.json                camera, scan, processing, dark, smile (keys in SECTIONS)
    config/wavelength_base.json          {"m", "c", "units": "nm"} (unbinned base dispersion)

Wavelength profiles are not stored here: they live in the camera profile
(``camera_profiles/<backend>/<model>_<serial>/wavelength/wavelength_bin<N>.json``, see
``modules.contracts.CalibrationStore``). ``active_wavelength`` names the one of those files that
gives ``m``/``c`` at startup (:meth:`ConfigStore.save_wavelength_default`); no copy is made.

Data conventions:
    ``m`` is nm per pixel (unbinned sensor), ``c`` is nm, exposure is ms.

Threading:
    Not thread-safe; use from one thread at a time and never in the frame loop.
"""

import json
import logging
import math
from pathlib import Path
import uuid

from modules.contracts import WavelengthCalibration

logger=logging.getLogger(__name__)
SECTIONS={
 'camera':('camera_backend','camera_id','camera_index','cti_path','default_gain','default_exposure_ms','default_bin','sensor_pixel_size','target_temperature_c','camera_profile_folder','acquisition_mode'),
 'scan':('stage_type','rotation_degree','rotation_speed_dps','linear_distance_mm','linear_speed_um_s','free_duration_s','scan_trim_extra_ms','stage_device'),
 'processing':('resolution','resolution_source','fwhm_step_factor','raw_inverted','rgb_target_wavelengths','preprocessing_backend','profile_timing','saturation_tracking','wavelength_range_nm','record_storage','record_slot_policy','record_lock_policy','record_max_locked_mib','record_block_mib','record_margin'),
 'dark':('dark_frame_n_frames',),
 'smile':(),
}
#: Where the base dispersion file is kept (relative to the project root).
WAVELENGTH_BASE='config/wavelength_base.json'
#: Where it was kept before (moved to :data:`WAVELENGTH_BASE` by :meth:`ConfigStore.repair_missing`).
LEGACY_WAVELENGTH_BASE='calibration/wavelength/base.json'

class ConfigStore:
    """Reads and writes the split settings directory and the active wavelength profile.

    Args:
        directory: Settings directory (e.g. ``<project>/config``). Resolved to an absolute
            path; its parent is the project root used for all manifest-relative paths.

    Attributes:
        directory: Absolute settings directory.
        root: Project root (``directory.parent``).
        manifest: Path of ``app.json`` inside ``directory``.
    """
    def __init__(self, directory, sections=None):
        """Resolve ``directory`` and derive the project root and manifest path (no I/O).

        Args:
            directory: Settings directory.
            sections: ``{section name: tuple of setting names}``; defaults to the legacy
                :data:`SECTIONS`. Applications pass the sections their modules own
                (see ``config.config_sections``).
        """
        self.sections=dict(SECTIONS if sections is None else sections)
        self.directory=Path(directory).resolve()
        self.root=self.directory.parent
        self.manifest=self.directory/'app.json'

    @staticmethod
    def _read(path):
        """Parse a JSON file that must contain an object.

        Raises:
            ValueError: The top-level JSON value is not an object.
        """
        result=json.loads(Path(path).read_text(encoding='utf-8-sig'))   # tolerate a BOM (Notepad/PowerShell)
        if not isinstance(result,dict):raise ValueError(f'Configuration must be an object: {path}')
        return result

    @staticmethod
    def _atomic(path,data):
        """Write ``data`` as JSON to a unique temporary file and move it over ``path``.

        Parent directories are created. The temp file is removed on failure, so ``path`` is
        either the old or the new content, never partial. NaN/inf are rejected.
        """
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def initialize(self,data):
        """Explicitly create a new settings directory; never overwrite one.

        Writes one JSON file per section (only the keys present in ``data``), the base
        wavelength file and finally the ``app.json`` manifest.

        Args:
            data: Flat settings dict containing the keys listed in ``SECTIONS`` (those
                that are present are stored) and the base dispersion ``m`` (nm/px,
                unbinned) and ``c`` (nm).

        Raises:
            FileExistsError: ``directory`` already exists.
            KeyError: ``m`` or ``c`` is missing from ``data``.
        """
        if self.directory.exists():raise FileExistsError(self.directory)
        refs={}
        for section,keys in self.sections.items():
            path=self.directory/(section+'.json')
            self._atomic(path,{k:data[k] for k in keys if k in data})
            refs[section]=path.name
        base=self.root/WAVELENGTH_BASE
        self._atomic(base,{'m':data['m'],'c':data['c'],'units':'nm'})
        self._atomic(self.manifest,{'format_version':1,'sections':refs,'wavelength_base':str(base.relative_to(self.root)),'active_wavelength':None})

    def repair_missing(self,defaults):
        """Recreate the settings files that are missing, from ``defaults``; return what was done.

        A deleted file must not stop the application from starting. Each of these is rebuilt
        and logged as a warning (the returned messages are for the user):

        * ``app.json``: a new manifest naming ``<section>.json`` and the base file, no active profile.
        * ``<section>.json``: the section's keys from ``defaults`` (an existing file is kept).
        * ``config/wavelength_base.json``: ``m``/``c`` from ``defaults``. One still at its older
          place (``calibration/wavelength/base.json``) is moved there instead.
        * The ``active_wavelength`` profile: not rebuilt; the manifest stops naming it, so the
          base ``m``/``c`` (and the per-camera ``wavelength_bin<N>.json`` files) are used.

        A file that exists but cannot be read (bad JSON, wrong format) is never overwritten:
        :meth:`read` still raises for it, as it may hold edits the user wants back.

        Args:
            defaults: Flat dict holding every section key plus ``m`` (nm/px, unbinned) and ``c`` (nm).

        Returns:
            list[str]: One message per recreated file; empty when nothing was missing.
        """
        repaired=[]
        def note(text):
            logger.warning('Configuration repaired: %s',text);repaired.append(text)
        if self.manifest.exists():
            manifest=self._read(self.manifest);changed=False
        else:
            manifest={'format_version':1,'sections':{},'wavelength_base':WAVELENGTH_BASE,'active_wavelength':None}
            changed=True;note(f'{self._show(self.manifest)} was missing; recreated')
        if manifest.get('format_version')!=1:return repaired          # read() reports it
        sections=manifest.setdefault('sections',{})
        for section,keys in self.sections.items():
            if section not in sections:
                sections[section]=section+'.json';changed=True
            path=self._section_path(manifest,section)
            if not path.exists():
                path=self.directory/(section+'.json')
                if sections[section]!=path.name:sections[section]=path.name;changed=True
                self._atomic(path,{k:defaults[k] for k in keys if k in defaults})
                note(f'{self._show(path)} was missing; recreated with default {section} settings')
        if manifest.setdefault('wavelength_base',WAVELENGTH_BASE)!=WAVELENGTH_BASE:
            old=self.root/manifest['wavelength_base'];new=self.root/WAVELENGTH_BASE
            if old.exists() and not new.exists():
                new.parent.mkdir(parents=True,exist_ok=True);old.replace(new)
                logger.info('Wavelength base moved from %s to %s',self._show(old),self._show(new))
            if new.exists() or not old.exists():
                manifest['wavelength_base']=WAVELENGTH_BASE;changed=True
        base=self.root/manifest['wavelength_base']
        if not base.exists():
            self._atomic(base,{'m':defaults['m'],'c':defaults['c'],'units':'nm'})
            note(f"{self._show(base)} was missing; recreated with default m={defaults['m']}, c={defaults['c']} nm "
                 '(per-camera wavelength files still take precedence)')
        active=manifest.get('active_wavelength')
        if active and not (self.root/active).exists():
            manifest['active_wavelength']=None;changed=True
            note(f'active wavelength profile {active} is missing; using the base m/c')
        if changed:self._atomic(self.manifest,manifest)
        return repaired

    def _show(self,path):
        """``path`` relative to the project root, for messages."""
        try:return str(Path(path).relative_to(self.root)).replace('\\','/')
        except ValueError:return str(path)

    def read(self):
        """Load all sections into one flat settings dict.

        The base ``m``/``c`` come from ``wavelength_base``. If the manifest names an
        ``active_wavelength`` profile, it is loaded, checked against the current camera
        settings, and overrides them: ``m`` becomes the profile's unbinned ``base_m``
        (nm/px), ``c`` its intercept (nm), and the profile object is added under
        ``_wavelength_profile``.

        Returns:
            dict: Merged section values plus ``m``, ``c`` (and ``_wavelength_profile``).

        An active profile whose ``compatibility`` block (camera backend/id/index,
        raw_inverted, bin) differs from the current settings is not applied (warning; base
        ``m``/``c`` are used), so changing the camera in ``camera.json`` always takes effect.

        Raises:
            ValueError: Unsupported ``format_version``, non-object JSON, base units not nm,
                or non-finite or non-positive base ``m``.
            KeyError: A required section, key or file reference is missing.
            OSError: A referenced file cannot be read.
        """
        manifest=self._read(self.manifest)
        if manifest.get('format_version')!=1:raise ValueError('Unsupported config format')
        data={}
        for section in self.sections:
            data.update(self._read(self._section_path(manifest,section)))
        base=self._read(self.root/manifest['wavelength_base'])
        if base.get('units')!='nm':raise ValueError('Wavelength base units must be nm')
        data['m']=float(base['m']);data['c']=float(base['c'])
        if not math.isfinite(data['m']) or data['m']<=0 or not math.isfinite(data['c']):
            raise ValueError('Invalid wavelength base coefficients')
        active=manifest.get('active_wavelength')
        if active:
            bundle=self._read(self.root/active)
            profile=WavelengthCalibration.load(self.root/active)
            current={'camera_backend':str(data['camera_backend']).lower(),'camera_id':int(data['camera_id']),'camera_index':int(data.get('camera_index',0)),'raw_inverted':bool(data['raw_inverted']),'camera_bin':int(data['default_bin'])}
            expected=self._compatibility(bundle)
            current={k:current.get(k) for k in expected}
            if current!=expected:
                # The camera/bin/orientation was changed (e.g. camera.json edited): never apply a fit
                # measured on another setting, but do not block startup either; use the base m/c.
                logger.warning('Active wavelength profile %s is for %s, current settings are %s; using base m/c',active,expected,current)
            else:
                data['m']=profile.base_m;data['c']=profile.c
                data['_wavelength_profile']=profile
        return data

    @staticmethod
    def _compatibility(bundle):
        """The camera setting a stored profile is valid for, as compared by :meth:`read`.

        A per-bin file of a camera profile has a ``camera_setting`` block (backend, index, bin,
        orientation); older ``profile_<uuid>.json`` files had a ``compatibility`` block (with
        the camera id too).
        """
        if 'compatibility' in bundle:
            return dict(bundle['compatibility'])
        s=bundle['camera_setting']
        return {'camera_backend':str(s['camera_backend']).lower(),'camera_index':int(s.get('camera_index',0)),
                'raw_inverted':bool(s.get('raw_inverted',False)),'camera_bin':int(s['camera_bin'])}

    def set_active_wavelength(self,path):
        """Point ``active_wavelength`` at ``path`` (a file under the project root), or clear it (``None``)."""
        manifest=self._read(self.manifest)
        manifest['active_wavelength']=None if path is None else Path(path).resolve().relative_to(self.root).as_posix()
        self._atomic(self.manifest,manifest)

    def _section_path(self,manifest,section):
        """File holding ``section``: the one named in the manifest, unless ``<section>.json`` was edited later.

        Older versions saved the startup bin into a generated ``camera_<uuid>.json`` and pointed the
        manifest at it, so edits to ``camera.json`` were ignored. The user-edited file wins when newer.
        """
        named=self.directory/manifest['sections'][section]
        plain=self.directory/(section+'.json')
        if named!=plain and plain.exists() and (not named.exists() or plain.stat().st_mtime>named.stat().st_mtime):
            logger.warning('Using %s (edited after %s named in app.json)',plain.name,named.name)
            return plain
        return named

    def update_section(self,section,values):
        """Write ``values`` into ``<section>.json``, keeping its other keys.

        Used to remember settings the user changes (camera gain/exposure/bin/target temperature,
        stage scan values) for the next start. The section the manifest names is read; the
        result goes to the plain ``<section>.json`` (the file users edit), and the manifest is
        repointed at it if it named another file. Unchanged values are not rewritten.

        Args:
            section: A section name, e.g. ``'camera'`` or ``'scan'``.
            values: ``{setting name: JSON value}``.

        Returns:
            bool: True if the file was written.

        Raises:
            KeyError: ``section`` is not in the manifest.
            ValueError: a value is NaN/inf (rejected by the atomic writer).
        """
        manifest=self._read(self.manifest)
        source=self._section_path(manifest,section)
        current=self._read(source) if source.exists() else {}
        target=self.directory/(section+'.json')
        merged={**current,**values}
        if merged==current and source==target:
            return False
        self._atomic(target,merged)
        if manifest['sections'][section]!=target.name:
            manifest['sections'][section]=target.name
            self._atomic(self.manifest,manifest)
        return True

    def update_section_entry(self,section,key,entry,value):
        """Set one entry of the object-valued setting ``key`` (``value=None`` removes it).

        The other entries are taken from the file as it is now, not from memory, so a hand
        edit or another copy of the app keeps its entries (used for the per-backend
        ``wavelength_range_nm``). Entry names match without regard to case (readers
        lower-case them), so a hand-written ``"POA"`` is replaced or removed too. Written as
        :meth:`update_section` writes.

        Args:
            section: A section name, e.g. ``'processing'``.
            key: The setting holding an object, e.g. ``'wavelength_range_nm'``.
            entry: The entry name inside it, e.g. the camera backend.
            value: Its new JSON value, or ``None`` to remove the entry.

        Returns:
            bool: True if the file was written.
        """
        manifest=self._read(self.manifest)
        source=self._section_path(manifest,section)
        current=self._read(source) if source.exists() else {}
        entries=current.get(key)
        entries=dict(entries) if isinstance(entries,dict) else {}
        entries={k:v for k,v in entries.items() if str(k).lower()!=str(entry).lower()}
        if value is not None:entries[entry]=value
        return self.update_section(section,{key:entries})

    def save_wavelength_default(self,profile,path):
        """Make the stored profile ``path`` the startup default, preserving split settings.

        ``path`` is the file the profile was saved to in the camera profile
        (``.../wavelength/wavelength_bin<N>.json``, ``CalibrationStore.save_wavelength``); no copy
        is written, so the camera profile stays the only place wavelength profiles live.
        Republishes ``app.json`` with ``active_wavelength`` pointing at it (and its camera
        section at ``camera.json``), then writes the profile's bin as ``default_bin`` into
        ``camera.json``.

        Args:
            profile: A ``WavelengthCalibration`` (validated here).
            path: The stored profile file; it must lie under the project root and hold ``profile``.

        Returns:
            pathlib.Path: ``path`` (resolved).

        Raises:
            ValueError: The profile is invalid, or ``path`` is outside the project or holds another profile.
            OSError: ``path`` cannot be read.
            KeyError: The manifest or camera section lacks required keys.
        """
        profile.validate()
        path=Path(path).resolve()
        try:path.relative_to(self.root)
        except ValueError:raise ValueError(f'{path} is not inside {self.root}') from None
        stored=WavelengthCalibration.load(path)
        if (int(stored.camera_bin)!=int(profile.camera_bin) or not math.isclose(stored.base_m,profile.base_m,rel_tol=1e-12)
                or not math.isclose(stored.c,profile.c,rel_tol=1e-12)):
            raise ValueError(f'{path.name} does not hold this wavelength profile')
        manifest=self._read(self.manifest)
        source=self._section_path(manifest,'camera')
        camera=self._read(source)
        camera_path=self.directory/'camera.json'
        manifest['sections']['camera']=camera_path.name
        manifest['active_wavelength']=path.relative_to(self.root).as_posix()
        self._atomic(self.manifest,manifest)
        # camera.json stays the one file users edit: the startup bin is written into it, not a copy.
        if camera['default_bin'] != profile.camera_bin or source!=camera_path:
            camera['default_bin']=profile.camera_bin
            self._atomic(camera_path,camera)
        return path
