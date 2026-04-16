#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Query photometric catalogs for stellar magnitudes.

Uses ``astroquery`` to fetch broadband photometry from Gaia DR2,
Pan-STARRS DR1, 2MASS, AllWISE, SDSS DR16, and Tycho-2, mapped to
the brutus filter naming convention defined in :mod:`brutus.data.filters`.

Requires ``astroquery`` and ``astropy`` (both are standard in most
astronomy Python environments but are not hard dependencies of brutus).

Examples
--------
Query photometry for a cluster by name::

    from brutus.data.query import query_photometry

    table = query_photometry("NGC 2682", radius=0.5)

Query a single star::

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    coord = SkyCoord(132.825, 11.8, unit="deg")
    table = query_photometry(coord, radius=10 * u.arcsec)

Save in the same FITS format used by brutus tutorials::

    from brutus.data.query import save_photometry

    save_photometry(table, "my_cluster.fits")
"""

import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, hstack, join
import astropy.units as u

from . import filters as brutus_filters

__all__ = [
    "query_photometry",
    "query_photometry_multi",
    "save_photometry",
    "SUPPORTED_GROUPS",
]

# ---------------------------------------------------------------------------
# Catalog configuration
# ---------------------------------------------------------------------------
# Each entry maps a brutus filter-group name to its Vizier catalog ID,
# the columns to request, and a mapping from Vizier column names to
# brutus output column names (mag, mag_err).
#
# The "extra" dict captures non-photometric columns to carry along
# (coordinates, IDs, astrometry).  These are only used from the *primary*
# catalog (Gaia DR2).

_CATALOGS = {
    "gaia": {
        "vizier_id": "I/345/gaia2",
        "vizier_columns": ["**"],
        "photo_map": {
            "Gmag": ("Gaia_G_DR2Rev", "e_Gmag", "Gaia_G_DR2Rev_Err"),
            "BPmag": ("Gaia_BP_DR2Rev", "e_BPmag", "Gaia_BP_DR2Rev_Err"),
            "RPmag": ("Gaia_RP_DR2Rev", "e_RPmag", "Gaia_RP_DR2Rev_Err"),
        },
        "extra_map": {
            "Source": "Gaia_DR2_ID",
            "RA_ICRS": "ra",
            "DE_ICRS": "dec",
            "Plx": "Parallax",
            "e_Plx": "Parallax_Err",
            "pmRA": "PM_RA",
            "e_pmRA": "PM_RA_Err",
            "pmDE": "PM_Dec",
            "e_pmDE": "PM_Dec_Err",
        },
        "ra_col": "RA_ICRS",
        "dec_col": "DE_ICRS",
    },
    "ps": {
        "vizier_id": "II/349/ps1",
        "vizier_columns": ["**"],
        "photo_map": {
            "gmag": ("PS_g", "e_gmag", "PS_g_Err"),
            "rmag": ("PS_r", "e_rmag", "PS_r_Err"),
            "imag": ("PS_i", "e_imag", "PS_i_Err"),
            "zmag": ("PS_z", "e_zmag", "PS_z_Err"),
            "ymag": ("PS_y", "e_ymag", "PS_y_Err"),
        },
        "extra_map": {},
        "ra_col": "RAJ2000",
        "dec_col": "DEJ2000",
    },
    "tmass": {
        "vizier_id": "II/246/out",
        "vizier_columns": ["**"],
        "photo_map": {
            "Jmag": ("2MASS_J", "e_Jmag", "2MASS_J_Err"),
            "Hmag": ("2MASS_H", "e_Hmag", "2MASS_H_Err"),
            "Kmag": ("2MASS_Ks", "e_Kmag", "2MASS_Ks_Err"),
        },
        "extra_map": {},
        "ra_col": "RAJ2000",
        "dec_col": "DEJ2000",
    },
    "wise": {
        "vizier_id": "II/328/allwise",
        "vizier_columns": ["**"],
        "photo_map": {
            "W1mag": ("WISE_W1", "e_W1mag", "WISE_W1_Err"),
            "W2mag": ("WISE_W2", "e_W2mag", "WISE_W2_Err"),
            "W3mag": ("WISE_W3", "e_W3mag", "WISE_W3_Err"),
            "W4mag": ("WISE_W4", "e_W4mag", "WISE_W4_Err"),
        },
        "extra_map": {},
        "ra_col": "RAJ2000",
        "dec_col": "DEJ2000",
    },
    "sdss": {
        "vizier_id": "V/154/sdss16",
        "vizier_columns": ["**"],
        "photo_map": {
            "umag": ("SDSS_u", "e_umag", "SDSS_u_Err"),
            "gmag": ("SDSS_g", "e_gmag", "SDSS_g_Err"),
            "rmag": ("SDSS_r", "e_rmag", "SDSS_r_Err"),
            "imag": ("SDSS_i", "e_imag", "SDSS_i_Err"),
            "zmag": ("SDSS_z", "e_zmag", "SDSS_z_Err"),
        },
        "extra_map": {},
        "ra_col": "RA_ICRS",
        "dec_col": "DE_ICRS",
    },
    "tycho": {
        "vizier_id": "I/259/tyc2",
        "vizier_columns": ["**"],
        "photo_map": {
            "BTmag": ("Tycho_B", "e_BTmag", "Tycho_B_Err"),
            "VTmag": ("Tycho_V", "e_VTmag", "Tycho_V_Err"),
        },
        "extra_map": {},
        "ra_col": "RA(ICRS)",
        "dec_col": "DE(ICRS)",
    },
}

SUPPORTED_GROUPS = list(_CATALOGS.keys())
"""Supported filter-group names for :func:`query_photometry`."""

# XMatch catalog identifiers (prefixed with "vizier:" for the CDS XMatch
# service).  These mirror _CATALOGS but use the format expected by
# ``astroquery.xmatch.XMatch.query()``.
_XMATCH_CATALOGS = {
    "ps": "vizier:II/349/ps1",
    "tmass": "vizier:II/246/out",
    "wise": "vizier:II/328/allwise",
    "sdss": "vizier:V/154/sdss16",
    "tycho": "vizier:I/259/tyc2",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_target(target):
    """Return a `SkyCoord` from a target name or pass through a SkyCoord."""
    if isinstance(target, SkyCoord):
        return target
    from astroquery.simbad import Simbad

    result = Simbad.query_object(target)
    if result is None:
        raise ValueError(f"Could not resolve target name: {target!r}")
    ra = result["ra"][0]
    dec = result["dec"][0]
    return SkyCoord(ra, dec, unit=(u.deg, u.deg))


def _query_vizier(catalog_id, coord, radius, vizier_columns):
    """Run a Vizier cone search, returning a single Table or None."""
    from astroquery.vizier import Vizier

    v = Vizier(columns=vizier_columns, row_limit=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = v.query_region(coord, radius=radius, catalog=catalog_id)
    if result is None or len(result) == 0:
        return None
    return result[0]


def _extract_photometry(vizier_table, photo_map):
    """Pull mag/err columns from a Vizier table and rename to brutus names.

    Returns an `astropy.Table` with the renamed columns.
    """
    out = Table()
    for viz_mag, (brutus_mag, viz_err, brutus_err) in photo_map.items():
        if viz_mag in vizier_table.colnames:
            mag = np.array(vizier_table[viz_mag], dtype=np.float64)
            # Vizier uses masked arrays; convert masks to NaN
            if hasattr(vizier_table[viz_mag], "mask"):
                mag[vizier_table[viz_mag].mask] = np.nan
            out[brutus_mag] = mag
        else:
            out[brutus_mag] = np.full(len(vizier_table), np.nan)

        if viz_err in vizier_table.colnames:
            err = np.array(vizier_table[viz_err], dtype=np.float64)
            if hasattr(vizier_table[viz_err], "mask"):
                err[vizier_table[viz_err].mask] = np.nan
            out[brutus_err] = err
        else:
            out[brutus_err] = np.full(len(vizier_table), np.nan)
    return out


def _extract_extras(vizier_table, extra_map):
    """Pull non-photometric columns and rename."""
    out = Table()
    for viz_col, brutus_col in extra_map.items():
        if viz_col in vizier_table.colnames:
            out[brutus_col] = vizier_table[viz_col]
    return out


def _crossmatch(primary_coords, secondary_coords, max_sep=2.0 * u.arcsec):
    """Nearest-neighbour crossmatch.  Returns index array and separation.

    For each primary source, finds the nearest secondary source.
    Sources with no match within ``max_sep`` get index = -1.
    """
    idx, sep, _ = primary_coords.match_to_catalog_sky(secondary_coords)
    idx[sep > max_sep] = -1
    return idx, sep


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def query_photometry(
    target,
    radius=5.0,
    groups=None,
    crossmatch_radius=2.0,
):
    """Query photometric catalogs and return a unified table.

    The primary catalog is always Gaia DR2, which provides positions,
    parallaxes, proper motions, and Gaia photometry.  Additional catalogs
    are cross-matched to the Gaia source list by position.

    Parameters
    ----------
    target : str or `~astropy.coordinates.SkyCoord`
        Target name (resolved via SIMBAD) or sky coordinate for the
        cone-search centre.
    radius : float or `~astropy.units.Quantity`, optional
        Cone-search radius.  If a plain float, interpreted as arcminutes.
        Default is ``5.0`` arcmin.
    groups : list of str, optional
        Which filter groups to query.  Must be a subset of
        :data:`SUPPORTED_GROUPS`.  Default is
        ``['gaia', 'ps', 'tmass']``.
    crossmatch_radius : float or `~astropy.units.Quantity`, optional
        Maximum separation for cross-matching secondary catalogs to the
        Gaia source list.  If a plain float, interpreted as arcseconds.
        Default is ``2.0`` arcsec.

    Returns
    -------
    table : `~astropy.table.Table`
        Unified table with one row per Gaia source.  Columns follow the
        brutus naming convention: ``{filter_name}`` for magnitudes and
        ``{filter_name}_Err`` for uncertainties.  Astrometric columns
        (``Parallax``, ``PM_RA``, etc.) and Galactic coordinates
        (``l``, ``b``) are included.

    Raises
    ------
    ValueError
        If ``target`` is a string that cannot be resolved by SIMBAD, or
        if an unsupported group name is given.
    ImportError
        If ``astroquery`` is not installed.
    """
    try:
        from astroquery.vizier import Vizier  # noqa: F401
    except ImportError:
        raise ImportError(
            "astroquery is required for query_photometry. "
            "Install it with: pip install astroquery"
        )

    if groups is None:
        groups = ["gaia", "ps", "tmass"]
    bad = set(groups) - set(SUPPORTED_GROUPS)
    if bad:
        raise ValueError(
            f"Unsupported group(s): {bad}. "
            f"Supported: {SUPPORTED_GROUPS}"
        )

    # Ensure gaia is first (it is the primary catalog).
    if "gaia" not in groups:
        groups = ["gaia"] + list(groups)

    # Resolve target and radius.
    coord = _resolve_target(target)
    if not isinstance(radius, u.Quantity):
        radius = radius * u.arcmin
    if not isinstance(crossmatch_radius, u.Quantity):
        crossmatch_radius = crossmatch_radius * u.arcsec

    # ------------------------------------------------------------------
    # Step 1: query Gaia DR2 (primary catalog)
    # ------------------------------------------------------------------
    gaia_cfg = _CATALOGS["gaia"]
    gaia_raw = _query_vizier(
        gaia_cfg["vizier_id"], coord, radius, gaia_cfg["vizier_columns"]
    )
    if gaia_raw is None or len(gaia_raw) == 0:
        raise ValueError(
            f"No Gaia DR2 sources found within {radius} of {coord}"
        )

    # Build primary table: extras + photometry
    primary = _extract_extras(gaia_raw, gaia_cfg["extra_map"])
    primary_phot = _extract_photometry(gaia_raw, gaia_cfg["photo_map"])
    result = hstack([primary, primary_phot])

    # Primary sky coordinates for cross-matching
    primary_coords = SkyCoord(
        gaia_raw[gaia_cfg["ra_col"]], gaia_raw[gaia_cfg["dec_col"]],
        unit=(u.deg, u.deg),
    )

    # Add Galactic coordinates
    galactic = primary_coords.galactic
    result["l"] = galactic.l.deg
    result["b"] = galactic.b.deg

    n_primary = len(result)

    # ------------------------------------------------------------------
    # Step 2: query and cross-match secondary catalogs
    # ------------------------------------------------------------------
    for group in groups:
        if group == "gaia":
            continue
        cfg = _CATALOGS[group]

        raw = _query_vizier(
            cfg["vizier_id"], coord, radius, cfg["vizier_columns"]
        )
        if raw is None or len(raw) == 0:
            # No data — fill with NaN columns
            phot_empty = Table()
            for viz_mag, (b_mag, viz_err, b_err) in cfg["photo_map"].items():
                phot_empty[b_mag] = np.full(n_primary, np.nan)
                phot_empty[b_err] = np.full(n_primary, np.nan)
            result = hstack([result, phot_empty])
            continue

        # Extract photometry from the secondary catalog
        sec_phot = _extract_photometry(raw, cfg["photo_map"])

        # Build secondary coordinates
        sec_coords = SkyCoord(
            raw[cfg["ra_col"]], raw[cfg["dec_col"]],
            unit=(u.deg, u.deg),
        )

        # Cross-match: for each Gaia source, find nearest secondary
        idx, sep = _crossmatch(primary_coords, sec_coords, crossmatch_radius)

        # Build aligned photometry table
        aligned = Table()
        for colname in sec_phot.colnames:
            col_data = np.full(n_primary, np.nan)
            matched = idx >= 0
            col_data[matched] = sec_phot[colname][idx[matched]]
            aligned[colname] = col_data

        result = hstack([result, aligned])

    print(
        f"Queried {len(result)} Gaia DR2 sources within {radius} "
        f"of {coord.to_string('hmsdms')}"
    )
    n_groups = len(groups)
    n_phot_cols = sum(
        len(_CATALOGS[g]["photo_map"]) for g in groups
    )
    print(f"  Catalogs: {', '.join(groups)} ({n_phot_cols} filters)")
    for group in groups:
        cfg = _CATALOGS[group]
        for viz_mag, (b_mag, viz_err, b_err) in cfg["photo_map"].items():
            n_valid = np.sum(np.isfinite(result[b_mag]))
            print(
                f"    {b_mag:>20s}: "
                f"{n_valid:5d}/{n_primary} ({100*n_valid/n_primary:.0f}%)"
            )

    return result


def query_photometry_multi(
    source_ids,
    groups=None,
    crossmatch_radius=2.0,
    batch_size=5000,
):
    """Query photometric catalogs for a list of Gaia DR2 source IDs.

    This function is designed for querying specific stars (e.g. confirmed
    cluster members) rather than all sources in a region.  It uses:

    - **Vizier** to fetch Gaia DR2 data in spatial batches, filtering to
      the requested source IDs locally.
    - **CDS XMatch** to cross-match the Gaia positions against secondary
      catalogs in a single server-side call per catalog.

    Both services handle rate limiting internally and avoid overloading
    any single endpoint.

    Parameters
    ----------
    source_ids : array-like of int
        Gaia DR2 ``source_id`` values.
    groups : list of str, optional
        Which filter groups to query.  Must be a subset of
        :data:`SUPPORTED_GROUPS`.  Default is
        ``['gaia', 'ps', 'tmass']``.
    crossmatch_radius : float or `~astropy.units.Quantity`, optional
        Maximum separation for cross-matching secondary catalogs.
        If a plain float, interpreted as arcseconds.  Default is ``2.0``.
    batch_size : int, optional
        Number of source IDs to process per Vizier spatial query.
        Default is ``5000``.

    Returns
    -------
    table : `~astropy.table.Table`
        Unified table with one row per matched Gaia source, in the same
        format as :func:`query_photometry`.

    Raises
    ------
    ValueError
        If no Gaia sources are found for the given IDs, or if an
        unsupported group name is given.
    ImportError
        If ``astroquery`` is not installed.
    """
    try:
        from astroquery.vizier import Vizier  # noqa: F401
        from astroquery.xmatch import XMatch
    except ImportError:
        raise ImportError(
            "astroquery is required for query_photometry_multi. "
            "Install it with: pip install astroquery"
        )

    if groups is None:
        groups = ["gaia", "ps", "tmass"]
    bad = set(groups) - set(SUPPORTED_GROUPS)
    if bad:
        raise ValueError(
            f"Unsupported group(s): {bad}. "
            f"Supported: {SUPPORTED_GROUPS}"
        )
    if "gaia" not in groups:
        groups = ["gaia"] + list(groups)
    if not isinstance(crossmatch_radius, u.Quantity):
        crossmatch_radius = crossmatch_radius * u.arcsec

    source_ids = np.asarray(source_ids, dtype=np.int64)
    id_set = set(source_ids)
    n_requested = len(source_ids)

    # ------------------------------------------------------------------
    # Step 1: Fetch Gaia DR2 data via Vizier in spatial batches
    # ------------------------------------------------------------------
    # Strategy: Gaia source_ids encode a HEALPix index, so nearby IDs
    # are near each other on the sky.  We sort by source_id, split into
    # batches, query the bounding circle of each batch, and filter to
    # the requested IDs locally.
    sorted_ids = np.sort(source_ids)
    gaia_cfg = _CATALOGS["gaia"]
    gaia_tables = []

    for start in range(0, len(sorted_ids), batch_size):
        batch_ids = sorted_ids[start : start + batch_size]
        batch_set = set(batch_ids)

        # We need sky positions to query Vizier.  Use the first ID in the
        # batch to do an initial small query, then expand the radius.
        # A more robust approach: query a generous region and filter.
        # For Gaia DR2, source_id bits 35-62 encode HEALPix level-12.
        # We extract approximate positions from the HEALPix index.
        try:
            import healpy as hp

            hpx_indices = batch_ids >> 35
            nside = 2**12
            ra_approx, dec_approx = hp.pix2ang(
                nside, hpx_indices, nest=True, lonlat=True
            )
        except (ImportError, Exception):
            # Fallback: query first source to get approximate position
            v = Vizier(columns=["Source", "RA_ICRS", "DE_ICRS"], row_limit=1)
            # Search the whole sky for this specific source
            result = v.query_constraints(
                catalog=gaia_cfg["vizier_id"],
                Source=str(batch_ids[0]),
            )
            if result is None or len(result) == 0:
                continue
            ra_approx = np.array([result[0]["RA_ICRS"][0]])
            dec_approx = np.array([result[0]["DE_ICRS"][0]])

        # Compute bounding circle for this batch
        coords_approx = SkyCoord(ra_approx, dec_approx, unit="deg")
        centre = SkyCoord(
            np.mean(ra_approx), np.mean(dec_approx), unit="deg"
        )
        if len(coords_approx) > 1:
            seps = centre.separation(coords_approx)
            # Add generous padding (0.1 deg) to account for HEALPix
            # approximation error
            search_radius = seps.max() + 0.1 * u.deg
        else:
            search_radius = 0.1 * u.deg

        raw = _query_vizier(
            gaia_cfg["vizier_id"],
            centre,
            search_radius,
            gaia_cfg["vizier_columns"],
        )
        if raw is None or len(raw) == 0:
            continue

        # Filter to requested source IDs
        source_col = np.array(raw["Source"], dtype=np.int64)
        keep = np.array([s in batch_set for s in source_col])
        if np.sum(keep) == 0:
            continue
        gaia_tables.append(raw[keep])

    if not gaia_tables:
        raise ValueError(
            f"No Gaia DR2 sources found for {n_requested} source IDs"
        )

    from astropy.table import vstack as table_vstack

    gaia_raw = table_vstack(gaia_tables)

    # Deduplicate (a source may appear in overlapping batches)
    source_col = np.array(gaia_raw["Source"], dtype=np.int64)
    _, unique_idx = np.unique(source_col, return_index=True)
    gaia_raw = gaia_raw[np.sort(unique_idx)]

    # Build primary table
    primary = _extract_extras(gaia_raw, gaia_cfg["extra_map"])
    primary_phot = _extract_photometry(gaia_raw, gaia_cfg["photo_map"])
    result = hstack([primary, primary_phot])

    # Add Galactic coordinates
    primary_coords = SkyCoord(
        gaia_raw[gaia_cfg["ra_col"]],
        gaia_raw[gaia_cfg["dec_col"]],
        unit=(u.deg, u.deg),
    )
    galactic = primary_coords.galactic
    result["l"] = galactic.l.deg
    result["b"] = galactic.b.deg

    n_found = len(result)

    # ------------------------------------------------------------------
    # Step 2: Cross-match secondary catalogs via CDS XMatch
    # ------------------------------------------------------------------
    # Build a lightweight table with (ra, dec, _idx) for XMatch upload
    xmatch_input = Table(
        {
            "ra": np.array(result["ra"], dtype=np.float64),
            "dec": np.array(result["dec"], dtype=np.float64),
            "_idx": np.arange(n_found),
        }
    )

    for group in groups:
        if group == "gaia":
            continue
        cfg = _CATALOGS[group]
        xcat = _XMATCH_CATALOGS.get(group)
        if xcat is None:
            continue

        try:
            xresult = XMatch.query(
                cat1=xmatch_input,
                cat2=xcat,
                max_distance=crossmatch_radius,
                colRA1="ra",
                colDec1="dec",
            )
        except Exception:
            xresult = None

        if xresult is None or len(xresult) == 0:
            # No matches — fill with NaN columns
            for viz_mag, (b_mag, viz_err, b_err) in cfg["photo_map"].items():
                result[b_mag] = np.full(n_found, np.nan)
                result[b_err] = np.full(n_found, np.nan)
            continue

        # XMatch may return multiple matches per input source.
        # Keep only the closest match (smallest angDist) for each _idx.
        xresult.sort("angDist")
        _, first_idx = np.unique(xresult["_idx"], return_index=True)
        xresult = xresult[first_idx]

        # Extract photometry and align to primary table
        sec_phot = _extract_photometry(xresult, cfg["photo_map"])
        xmatch_idx = np.array(xresult["_idx"])

        for colname in sec_phot.colnames:
            col_data = np.full(n_found, np.nan)
            col_data[xmatch_idx] = sec_phot[colname]
            result[colname] = col_data

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    n_phot_cols = sum(len(_CATALOGS[g]["photo_map"]) for g in groups)
    print(
        f"Queried {n_found} of {n_requested} Gaia DR2 source IDs"
    )
    print(f"  Catalogs: {', '.join(groups)} ({n_phot_cols} filters)")
    for group in groups:
        cfg = _CATALOGS[group]
        for viz_mag, (b_mag, viz_err, b_err) in cfg["photo_map"].items():
            n_valid = np.sum(np.isfinite(result[b_mag]))
            print(
                f"    {b_mag:>20s}: "
                f"{n_valid:5d}/{n_found} ({100 * n_valid / n_found:.0f}%)"
            )

    return result


def save_photometry(table, filename, overwrite=True):
    """Save a photometry table to FITS.

    The output format matches the convention used in the brutus tutorial
    data files (e.g. ``NGC_2682.fits``): one row per source with
    magnitude / error column pairs named after brutus filters.

    Parameters
    ----------
    table : `~astropy.table.Table`
        Table returned by :func:`query_photometry`.
    filename : str
        Output FITS file path.
    overwrite : bool, optional
        Whether to overwrite an existing file.  Default is ``True``.
    """
    table.write(filename, format="fits", overwrite=overwrite)
    print(f"Saved {len(table)} sources to {filename}")
