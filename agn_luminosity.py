#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astroquery.ipac.ned import Ned
from astroquery.vizier import Vizier


# =============================================================================
# 1. Network and Basic Configuration
# =============================================================================

os.environ['http_proxy'] = 'http://127.0.0.1:10808'
os.environ['https_proxy'] = 'http://127.0.0.1:10808'

warnings.filterwarnings('ignore')

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

Ned.TIMEOUT = 30
Vizier.TIMEOUT = 30


# =============================================================================
# 2. AGN Sample List
# =============================================================================

def get_agn_name_list(limit=200):

    backup_list = [
        'NGC 1068', 'NGC 1275', 'M87', '3C 273', 'Cen A', 'Cygnus A',
        'Mrk 421', 'Mrk 501', 'OJ 287', 'BL Lacertae', 'NGC 4151',
        '3C 48', '3C 120', 'PKS 2155-304', 'AP Librae', '3C 279',
        '3C 454.3', 'TXS 0506+056', 'S5 0716+714', 'PKS 1510-089',

        'NGC 5548', 'NGC 4051', 'NGC 4388', 'NGC 3227', 'NGC 7469',
        'Mrk 335', 'Mrk 817', 'Mrk 509', 'NGC 1365', 'NGC 2110',
        'NGC 2992', 'NGC 3516', 'NGC 3783', 'NGC 4258', 'NGC 4593',
        'NGC 5506', 'NGC 7582', 'NGC 7172', 'NGC 1097', 'NGC 3081',

        'Mrk 3', 'Mrk 79', 'Mrk 279', 'Mrk 348', 'Mrk 478',
        'Mrk 841', 'Mrk 1040', 'Mrk 1095', 'NGC 5929', 'NGC 2273',

        'NGC 2639', 'NGC 3147', 'NGC 4579', 'NGC 4639', 'NGC 6814',

        'Ton 618', 'PG 1302-102', 'PG 0804+761', 'PG 1211+143',
        '3C 9', '3C 147', '3C 196', '3C 286', '3C 295', '3C 380',

        '1H 0323+342', 'Fairall 9', 'CTA 102', '3C 345', 'OX 169',

        'Fornax A', 'Pictor A', 'Hercules A', '3C 111', '3C 227',
        '3C 382', '3C 390.3', '3C 445',

        'Ark 120', 'Ark 564', 'IC 4329A', 'MCG-6-30-15',

        'PKS 0528+134', 'PKS 0537-441', 'PKS 0735+17',
        'PKS 0208-512', 'AO 0235+164',

        'OJ 248', 'OJ 049', 'ON 231', 'ON 325', 'OQ 530',

        '1ES 1959+650', '1ES 2344+514', 'H 1426+428',
        'PKS 2005-489',

        'NGC 1052', 'NGC 4261', 'NGC 3894', 'NGC 6500'
    ]

    extended_list = [
        'NGC 1386', 'NGC 1566', 'NGC 3393', 'NGC 4395',
        'NGC 4945', 'NGC 5128', 'NGC 5252', 'NGC 5643',
        'NGC 5728', 'NGC 6300', 'NGC 6810', 'NGC 7314',
        'NGC 7674', 'IC 5063', 'Circinus Galaxy',

        'Mrk 10', 'Mrk 78', 'Mrk 110', 'Mrk 205',
        'Mrk 231', 'Mrk 273', 'Mrk 290', 'Mrk 315',
        'Mrk 590', 'Mrk 766', 'Mrk 896', 'Mrk 926',
        'Mrk 1018',

        'PG 0052+251', 'PG 0844+349', 'PG 0953+414',
        'PG 1116+215', 'PG 1411+442', 'PG 1426+015',
        'PG 1613+658', 'PG 1700+518', 'PG 2130+099',
        'PG 2214+139',

        'I Zwicky 1', 'PHL 1092', 'PDS 456',

        '3C 47', '3C 109', '3C 207', '3C 212',
        '3C 245', '3C 287', '3C 334', '3C 336',
        '3C 432',

        '3C 15', '3C 17', '3C 31', '3C 33',
        '3C 61.1', '3C 79', '3C 83.1', '3C 133',
        '3C 219', '3C 236', '3C 264', '3C 293',
        '3C 303', '3C 305', '3C 310', '3C 321',
        '3C 338', '3C 353', '3C 388', '3C 401',
        '3C 433', '3C 438',

        '4C +29.30', '4C +12.50',

        'W Comae', 'S4 0954+65', 'S5 1803+784',
        'S5 2007+777', 'TXS 1508+056',

        '1ES 0229+200', '1ES 0347-121',
        '1ES 0414+009', '1ES 0806+524',
        '1ES 1011+496', '1ES 1218+304',
        '1ES 1312-423', '1ES 1741+196',

        'PKS 0048-09', 'PKS 0426-380',
        'PKS 0447-439', 'PKS 0558-504',
        'PKS 0903-57', 'PKS 1144-379',
        'PKS 1424-418', 'PKS 1502+106',
        'PKS 2142-75',

        'CTA 26', 'DA 193', 'NRAO 140', 'NRAO 530'
    ]

    full_list = list(dict.fromkeys(backup_list + extended_list))

    return full_list[:limit]


# =============================================================================
# 3. Black Hole Mass Query
# =============================================================================

BH_MASS_CATALOGS = [
    {
        "catalog": "J/ApJS/261/2/table9",
        "source": "BASS_DR2",
        "mass_cols": ["logMBH"],
        "method_col": "Method",
        "default_method": "BASS best mass",
        "radius_arcsec": 5.0,
    },
    {
        "catalog": "J/ApJ/831/134/table2",
        "source": "van_den_Bosch_2016",
        "mass_cols": ["logBHMass"],
        "method_col": None,
        "default_method": "direct/dynamical BH-mass compilation",
        "radius_arcsec": 5.0,
    },
    {
        "catalog": "J/ApJS/194/45/catalog",
        "source": "Shen_2011",
        "mass_cols": ["logBH"],
        "method_col": None,
        "default_method": "fiducial single-epoch virial mass",
        "radius_arcsec": 2.0,
    },
]


def _safe_float(value):
    """Safely convert a VizieR cell value to float; return NaN if invalid/masked."""
    try:
        if np.ma.is_masked(value):
            return np.nan
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except Exception:
        return np.nan


def _catalog_coordinates(table):
    """Identify coordinate columns across VizieR tables and return a SkyCoord."""
    coord_pairs = [
        ("RAJ2000", "DEJ2000"),
        ("_RAJ2000", "_DEJ2000"),
        ("RAdeg", "DEdeg"),
        ("RA_ICRS", "DE_ICRS"),
        ("RA", "DEC"),
    ]

    for ra_col, dec_col in coord_pairs:
        if ra_col in table.colnames and dec_col in table.colnames:
            try:
                ra = np.asarray(table[ra_col], dtype=float)
                dec = np.asarray(table[dec_col], dtype=float)
                return SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
            except Exception:
                continue

    return None


def get_black_hole_mass(target_coord):
    """Query central black hole mass log10(M_BH/M_sun) by catalog priority."""
    result = {
        "Log_M_BH": np.nan,
        "BH_Mass_Source": "None",
        "BH_Mass_Method": "",
        "BH_Mass_Match_arcsec": np.nan,
    }

    for spec in BH_MASS_CATALOGS:
        try:
            viz = Vizier(columns=["**"], row_limit=30, timeout=30)
            res = viz.query_region(
                target_coord,
                radius=spec["radius_arcsec"] * u.arcsec,
                catalog=spec["catalog"],
            )

            if len(res) == 0 or len(res[0]) == 0:
                continue

            table = res[0]
            cat_coords = _catalog_coordinates(table)
            if cat_coords is None or len(cat_coords) == 0:
                continue

            seps = target_coord.separation(cat_coords)
            nearest_index = int(np.argmin(seps))
            nearest_sep_arcsec = float(seps[nearest_index].to(u.arcsec).value)

            if nearest_sep_arcsec > spec["radius_arcsec"]:
                continue

            row = table[nearest_index]

            log_mass = np.nan
            for mass_col in spec["mass_cols"]:
                if mass_col in table.colnames:
                    value = _safe_float(row[mass_col])
                    if np.isfinite(value) and 4.0 <= value <= 12.0:
                        log_mass = value
                        break

            if not np.isfinite(log_mass):
                continue

            method = spec["default_method"]
            method_col = spec.get("method_col")
            if method_col and method_col in table.colnames:
                try:
                    raw_method = row[method_col]
                    if not np.ma.is_masked(raw_method):
                        raw_method = str(raw_method).strip()
                        if raw_method:
                            method = raw_method
                except Exception:
                    pass

            result["Log_M_BH"] = round(float(log_mass), 3)
            result["BH_Mass_Source"] = spec["source"]
            result["BH_Mass_Method"] = method
            result["BH_Mass_Match_arcsec"] = round(nearest_sep_arcsec, 4)

            return result

        except Exception:
            continue

    return result


# =============================================================================
# 4. Flux Density Unit Conversion to Jy
# =============================================================================

def convert_flux_to_jy(value, unit):
    """Convert flux density to Jy based on the unit string; return NaN if unknown."""
    if pd.isna(value) or not np.isfinite(value) or value <= 0:
        return np.nan

    unit_raw = "" if pd.isna(unit) else str(unit).strip().lower()
    unit_norm = (
        unit_raw.replace("μ", "u")
        .replace("µ", "u")
        .replace("micro", "u")
        .replace("milli", "m")
        .replace("nano", "n")
        .replace(" ", "")
        .replace("^", "")
        .replace("*", "")
    )

    if unit_norm in {"", "jy", "jansky", "janskys"}:
        return float(value)
    if "mjy" in unit_norm:
        return float(value) * 1e-3
    if "ujy" in unit_norm:
        return float(value) * 1e-6
    if "njy" in unit_norm:
        return float(value) * 1e-9
    if "w/m2/hz" in unit_norm or "wm-2hz-1" in unit_norm:
        return float(value) / 1e-26
    if "erg" in unit_norm and "cm" in unit_norm and "hz" in unit_norm:
        return float(value) / 1e-23
    return np.nan


# =============================================================================
# 5. Single AGN Processing (z, BH Mass, L_nu, Flux_uJy, Spectral Index)
# =============================================================================

def process_single_agn(name, target_freq_ghz=6.0):
    """
    Worker function to fetch redshift z, central BH mass (Log_M_BH),
    rest-frame 6 GHz luminosity L_nu (in units of 1e29 erg s^-1 Hz^-1),
    high-frequency flux density Flux_uJy (in uJy), and spectral index.
    """

    source_data = {
        'Source': name,
        'z': np.nan,
        'Log_M_BH': np.nan,
        'BH_Mass_Source': 'None',
        'BH_Mass_Method': '',
        'BH_Mass_Match_arcsec': np.nan,
        'L_nu': np.nan,
        'Flux_uJy': np.nan,
        'Spectral Index(F_ν-ν)': np.nan,
    }

    try:
        # 1. Retrieve redshift and coordinates from NED
        ned_obj = Ned.query_object(name)

        if len(ned_obj) == 0:
            return name, source_data, "Not found in NED"

        z = ned_obj['Redshift'][0]
        ra = ned_obj['RA'][0]
        dec = ned_obj['DEC'][0]

        if np.ma.is_masked(ra) or np.ma.is_masked(dec):
            return name, source_data, "No valid coords"

        coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')

        valid_z = (
            not np.ma.is_masked(z)
            and np.isfinite(float(z))
            and float(z) > 0
        )

        if valid_z:
            source_data['z'] = round(float(z), 4)

        # 2. Central black hole mass
        bh_props = get_black_hole_mass(target_coord=coord)
        source_data.update(bh_props)

        # 3. Spectral index, Flux_uJy, and K-corrected rest-frame 6 GHz luminosity
        try:
            photo_table = Ned.get_table(name, table='photometry')

            if len(photo_table) > 0:
                photo = photo_table.to_pandas()

                if (
                    'Observed Passband' in photo.columns
                    and 'Frequency' in photo.columns
                    and (
                        'Flux Density' in photo.columns
                        or 'Photometry Measurement' in photo.columns
                    )
                ):
                    photo['Frequency'] = pd.to_numeric(
                        photo['Frequency'], errors='coerce'
                    )

                    # Prefer NED's homogenized Flux Density column (already in Jy)
                    if 'Flux Density' in photo.columns:
                        flux_jy = pd.to_numeric(
                            photo['Flux Density'], errors='coerce'
                        )
                    else:
                        flux_jy = pd.Series(np.nan, index=photo.index)

                    # Fallback: convert Photometry Measurement to Jy using Units
                    if 'Photometry Measurement' in photo.columns:
                        raw_val = pd.to_numeric(
                            photo['Photometry Measurement'], errors='coerce'
                        )
                        units_col = (
                            photo['Units']
                            if 'Units' in photo.columns
                            else pd.Series("", index=photo.index)
                        )
                        converted_jy = [
                            convert_flux_to_jy(v, unit)
                            for v, unit in zip(raw_val, units_col)
                        ]
                        flux_jy = flux_jy.fillna(
                            pd.Series(converted_jy, index=photo.index)
                        )

                    photo['Flux_Jy'] = flux_jy
                    photo = photo[photo['Flux_Jy'] > 0]
                    photo['Passband'] = photo['Observed Passband'].astype(str)

                    # Filter radio measurements
                    radio = photo[
                        photo['Passband'].str.contains(
                            'GHz|MHz', case=False, na=False
                        )
                    ]

                    radio = radio.dropna(subset=['Frequency', 'Flux_Jy'])

                    if not radio.empty:
                        freqs = radio['Frequency'].to_numpy(dtype=float) / 1e9
                        fluxes = radio['Flux_Jy'].to_numpy(dtype=float)

                        valid = (
                            np.isfinite(freqs)
                            & np.isfinite(fluxes)
                            & (freqs > 0)
                            & (fluxes > 0)
                        )

                        freqs = freqs[valid]
                        fluxes = fluxes[valid]

                        if len(freqs) >= 2:
                            # Find measurements closest to 1.4 GHz and target frequency (6 GHz)
                            idx_low = np.abs(freqs - 1.4).argmin()
                            idx_high = np.abs(freqs - target_freq_ghz).argmin()

                            nu_l = freqs[idx_low]
                            f_l = fluxes[idx_low]

                            nu_h = freqs[idx_high]
                            f_h = fluxes[idx_high]

                            if nu_l != nu_h and f_l > 0 and f_h > 0:
                                # Spectral index: S_nu ∝ nu^alpha
                                alpha = np.log10(f_l / f_h) / np.log10(nu_l / nu_h)
                                source_data['Spectral Index(F_ν-ν)'] = round(
                                    float(alpha), 2
                                )

                                # Convert unified Jy flux to uJy
                                source_data['Flux_uJy'] = round(
                                    float(f_h) * 1e6, 2
                                )

                                # Compute K-corrected rest-frame 6 GHz luminosity
                                if valid_z:
                                    z_val = float(z)
                                    dl = (
                                        cosmo.luminosity_distance(z_val)
                                        .to(u.cm)
                                        .value
                                    )

                                    alpha_val = float(alpha)

                                    # Extrapolate observed flux to 6 GHz (in Jy)
                                    s6_obs_jy = float(f_h) * (
                                        (float(target_freq_ghz) / float(nu_h)) ** alpha_val
                                    )

                                    # K-corrected rest-frame 6 GHz luminosity (erg s^-1 Hz^-1)
                                    L_6_rest = (
                                        4.0 * np.pi * (dl ** 2) * s6_obs_jy * 1e-23
                                    ) / ((1.0 + z_val) ** (1.0 + alpha_val))

                                    # Store in units of 1e29 erg s^-1 Hz^-1
                                    source_data['L_nu'] = round(
                                        float(L_6_rest / 1e29), 3
                                    )

        except Exception:
            pass

        return name, source_data, "OK"

    except Exception as e:
        return name, source_data, f"Error: {str(e)[:50]}"


# =============================================================================
# 6. Concurrent Execution
# =============================================================================

def fetch_agn_data_concurrent(source_names, max_workers=5):

    results = []

    print(f"[*] Starting concurrent fetch engine (workers: {max_workers})...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(process_single_agn, name): name
            for name in source_names
        }

        for count, future in enumerate(as_completed(future_to_name), 1):
            name = future_to_name[future]

            try:
                ret_name, data, status = future.result()

                z_info = f"z={data['z']}" if pd.notna(data['z']) else "z=--"
                mass_info = (
                    f"logMBH={data['Log_M_BH']}"
                    if pd.notna(data['Log_M_BH'])
                    else "logMBH=--"
                )
                l_info = (
                    f"L_nu={data['L_nu']}"
                    if pd.notna(data['L_nu'])
                    else "L_nu=--"
                )
                flux_info = (
                    f"Flux={data['Flux_uJy']} uJy"
                    if pd.notna(data['Flux_uJy'])
                    else "Flux=--"
                )
                alpha_info = (
                    f"alpha={data['Spectral Index(F_ν-ν)']}"
                    if pd.notna(data['Spectral Index(F_ν-ν)'])
                    else "alpha=--"
                )

                print(
                    f"[{count:03d}/{len(source_names)}] "
                    f"{name:<18} | {status:<16} | "
                    f"{z_info:<10} | {mass_info:<14} | "
                    f"{l_info:<16} | {flux_info:<20} | {alpha_info}"
                )

                results.append(data)

            except Exception as e:
                print(
                    f"[{count:03d}/{len(source_names)}] "
                    f"{name:<18} | Fatal error: {e}"
                )

    return pd.DataFrame(results)


# =============================================================================
# 7. Main Entry Point
# =============================================================================

if __name__ == "__main__":

    agn_list = get_agn_name_list(limit=200)

    print(f"Starting data retrieval...\nNumber of AGNs = {len(agn_list)}")
    print("BH mass priority: BASS DR2 -> van den Bosch (2016) -> Shen et al. (2011)")

    t0 = time.time()

    df_final = fetch_agn_data_concurrent(agn_list, max_workers=5)

    print("\n" + "=" * 120)
    print(
        f"Extracted Results (z, BH Mass, L_nu, Flux_uJy, Spectral Index) | "
        f"Elapsed: {time.time() - t0:.1f} s"
    )
    print("=" * 120)
    print(df_final.to_string(index=False))

    output_file = "AGN_Luminosity_SpectralIndex_BHMass_Kcorr.xlsx"
    df_final.to_excel(output_file, index=False)

    print(f"\n[SUCCESS] Task completed. Data saved to {output_file}")
