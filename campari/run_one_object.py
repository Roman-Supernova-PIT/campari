# Standard Library
import pathlib
import warnings

# Common Library

import numpy as np
from numpy.linalg import LinAlgError
import multiprocessing
import scipy.sparse as sp
import sys

# Astronomy Library
from astropy.utils.exceptions import AstropyWarning
from erfa import ErfaWarning

# SN-PIT
from campari.data_construction import construct_images, prep_data_for_fit
from campari.model_building import (
    generate_guess,
    make_grid,
    build_model_for_one_image,
)
from campari.plotting import plot_cutouts
from campari.utils import (banner, calculate_local_surface_brightness, campari_lightcurve_model,
                           convert_band_name, get_weights)
from snappl.config import Config
from snappl.logger import SNLogger

# This supresses a warning because the Open Universe Simulations dates are not
# FITS compliant.
warnings.simplefilter("ignore", category=AstropyWarning)
# Because the Open Universe Sims have dates from the future, we supress a
# warning about using future dates.
warnings.filterwarnings("ignore", category=ErfaWarning)

r"""
Cole Meldorf 2025
Adapted from code by Pedro Bernardinelli

                    ___
                   / _ \___  __ _  ___ ____
                  / , _/ _ \/  ' \/ _ `/ _ \
                 /_/|_|\___/_/_/_/\_,_/_//_/
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢠⣔⣴⣦⣔⣠⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣼⣿⣭⣿⣟⣿⣿⣿⣅⢀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣾⣷⣾⣿⣿⣿⣿⣿⣿⣿⡶⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣄⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡇⠄⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⣠⠤⢤⣄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⡠⢒⣿⣿⣿⣠⠋⠀⠀⠀⠀⠀⠀⣀⣀⠤⠶⠿⠿⠛⠿⠿⠿⢻⢿⣿⣿⣿⠿⠟⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⡞⢀⣿⣿⣿⡟⠃⠀⠀⠀⣀⡰⠶⠛⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⠀⠃⠘⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠘⢧⣤⣈⣡⣤⠤⠴⠒⠊⠉⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀


                 _____  __     ___  __________
                / __/ |/ /    / _ \/  _/_  __/
               _\ \/    /    / ___// /  / /
              /___/_/|_/    /_/  /___/ /_/


"""


def _build_model_for_one_image_worker(index, kwarg_dict):
    image = _shared_image_list[index]
    whole_sca_wcs = _shared_whole_sca_wcs_list[index]
    return build_model_for_one_image(image=image, image_index=index, whole_sca_wcs=whole_sca_wcs, **kwarg_dict)


# Global variables
huge_value = 1e32
SNLogger.set_level("DEBUG")
# Set in run_one_object before forking workers for model building.
_shared_image_list = None
_shared_whole_sca_wcs_list = None


def run_one_object(diaobj=None, object_type=None, image_list=None, size=None, band=None, fetch_SED=None, sedlist=None,
                   subtract_background_method=None,
                   make_initial_guess=None, initial_flux_guess=None, weighting=None, method=None,
                   grid_type=None, pixel=None, noise=None,
                   spacing=None, percentiles=None,
                   save_model=False, prebuilt_psf_matrix=None,
                   prebuilt_sn_matrix=None, gaussian_var=None,
                   cutoff=None, error_floor=None, subsize=None,
                   nprocs=None, skip_common_zpting=False, allowed_pixel_flags=None,
                   dumo=False, require_no_transient_images=False):
    psf_matrix = []
    sn_matrix = []

    percentiles = []

    # Grab the WCS of each whole SCA before we throw away the full images. The cutouts only carry a cutout WCS,
    # but the PSFs must be evaluated at the object's location on the full SCA. get_wcs() only reads the header,
    # so this does not load any pixel data.
    whole_sca_wcs_list = [img.get_wcs() for img in image_list]

    # We switched from using different lettered (R062, Y106) bands to F + number bands (F062, F106) in the code at
    # some point, so this catches those cases.
    band = convert_band_name(band)

    cutout_image_list, image_list, sky_background, original_zpts, common_zpt = construct_images(image_list, diaobj,
                                                                     size, band=band,
                                                                     subtract_background_method=subtract_background_method,
                                                                     nprocs=nprocs,
                                                                     skip_common_zpting=skip_common_zpting,
                                                                     dumo=dumo)
    del image_list  # Save memory

    len_before = len(cutout_image_list)
    # construct_images preserves input order (with None for skipped images), so filter the WCS list with the
    # same mask to keep it aligned with the cutouts.
    keep = [i for i, a in enumerate(cutout_image_list) if a is not None]
    cutout_image_list = [cutout_image_list[i] for i in keep]
    whole_sca_wcs_list = [whole_sca_wcs_list[i] for i in keep]
    len_after = len(cutout_image_list)
    if len_before != len_after:
        SNLogger.warning(f"Removed {len_before - len_after} images from the cutout list because they were None.")
    if len_after == 0:
        raise ValueError("No images in the given image list or paths matched the requested band")
    sky_background = [a for a in sky_background if a is not None]

    # Non detection images first, then detection images, each sorted by MJD. Done on indices so that the same
    # reordering is applied to the whole SCA WCS list.
    in_window = [diaobj.mjd_start <= a.mjd <= diaobj.mjd_end for a in cutout_image_list]
    detect_idx = [i for i, w in enumerate(in_window) if w]
    nondetect_idx = [i for i, w in enumerate(in_window) if not w]
    detect_idx = [detect_idx[j] for j in np.argsort([cutout_image_list[i].mjd for i in detect_idx])]
    nondetect_idx = [nondetect_idx[j] for j in np.argsort([cutout_image_list[i].mjd for i in nondetect_idx])]
    num_detect_images = len(detect_idx)

    # Without a no-transient image, a constant flux can be traded between the transient and the galaxy model, so the
    # lightcurve has an arbitrary offset. Checked here, not when the images are selected, because construct_images has
    # only now dropped the images that do not contain the object. With no galaxy model there is nothing to trade with.
    if require_no_transient_images and len(nondetect_idx) == 0 and grid_type != "none" and object_type != "star":
        raise ValueError(
            f"No non-detection images were found for {diaobj.name}: all {num_detect_images} usable images are between"
            f" transient_start ({diaobj.mjd_start}) and transient_end ({diaobj.mjd_end}), so the transient flux is"
            " degenerate with the galaxy model. Change the transient window or add images outside it. To run anyway,"
            " pass '--max_no_transient_images 0'; for stars, pass '--object_type star'."
        )

    order = nondetect_idx + detect_idx
    cutout_image_list = [cutout_image_list[i] for i in order]
    whole_sca_wcs_list = [whole_sca_wcs_list[i] for i in order]
    sky_background = [sky_background[i] for i in order]

    noise_maps = [im.noise for im in cutout_image_list]

    if Config.get().value("photometry.campari.preplot_cutouts"):
        plot_cutouts(cutout_image_list, diaobj.ra, diaobj.dec, diaobj=diaobj,
                     output_path=pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) /
                     f"cutouts_{diaobj.name}.png")

    sim_galra = None
    sim_galdec = None
    galaxy_images = None

    # Build the background grid
    if not grid_type == "none":
        if object_type == "star":
            SNLogger.warning("For fitting stars, you probably dont want a grid.")
        ra_grid, dec_grid = make_grid(grid_type, cutout_image_list, diaobj.ra, diaobj.dec,
                                      percentiles=percentiles, single_ra=sim_galra,
                                      single_dec=sim_galdec, spacing=spacing,
                                      subsize=subsize)
    else:
        ra_grid = np.array([])
        dec_grid = np.array([])

    # Using the images, hazard an initial guess.
    # The num_total_images - num_detect_images check is to ensure we have
    # pre-detection images. Otherwise, initializing the model guess does not
    # make sense.
    num_total_images = len(cutout_image_list)
    num_nondetect_images = num_total_images - num_detect_images
    if make_initial_guess and num_nondetect_images != 0 and grid_type != "none":
        SNLogger.debug("Making initial guess for the model")
        x0test = generate_guess(cutout_image_list[:num_nondetect_images],
                                ra_grid, dec_grid)
        x0_vals_for_sne = np.full(num_total_images, initial_flux_guess)
        x0test = np.concatenate([x0test, x0_vals_for_sne], axis=0)
        SNLogger.debug(f"setting initial guess to {initial_flux_guess}")

    else:
        x0test = None

    banner("Building Model")

    no_transient_cutouts = [a for a in cutout_image_list if a.mjd < diaobj.mjd_start or a.mjd > diaobj.mjd_end]
    if len(no_transient_cutouts) > 0:
        LSB = calculate_local_surface_brightness(no_transient_cutouts, cutout_pix=2, zp=common_zpt)
    else:
        # This is used for stars only, essentially. LSB just can't be None.
        LSB = calculate_local_surface_brightness(cutout_image_list, cutout_pix=2, zp=common_zpt)

    # Build the backgrounds loop
    model_results = []
    kwarg_dict = {"ra": diaobj.ra, "dec": diaobj.dec, "grid_type": grid_type,
                  "ra_grid": ra_grid, "dec_grid": dec_grid, "size": size, "pixel": pixel,
                  "band": band,
                  "sedlist": sedlist,
                  "num_total_images": num_total_images,
                  "num_detect_images": num_detect_images, "prebuilt_psf_matrix": prebuilt_psf_matrix,
                  "prebuilt_sn_matrix": prebuilt_sn_matrix, "subtract_background_method": subtract_background_method}

    if nprocs > 1:
        SNLogger.debug(f"Using {nprocs} processes for model building")
        global _shared_image_list, _shared_whole_sca_wcs_list
        _shared_image_list = cutout_image_list
        _shared_whole_sca_wcs_list = whole_sca_wcs_list
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(nprocs) as pool:
            for i, image in enumerate(cutout_image_list):
                model_results.append(pool.apply_async(_build_model_for_one_image_worker,
                                                      args=(i, kwarg_dict)))
            pool.close()
            pool.join()

    else:
        print("Total len of cutout_image_list:", len(cutout_image_list))
        for i, image in enumerate(cutout_image_list):
            print("starting image:", i)
            model_results.append(build_model_for_one_image(**{"image": image, "image_index": i,
                                                              "whole_sca_wcs": whole_sca_wcs_list[i], **kwarg_dict}))

    for result in model_results:
        if nprocs > 1:
            bg_model, transient_model = result.get()
        else:
            bg_model, transient_model = result
        psf_matrix.append(bg_model)
        if transient_model is not None:
            sn_matrix.append(transient_model)

    banner("Lin Alg Section")
    if prebuilt_psf_matrix is None:
        psf_matrix = np.vstack(np.array(psf_matrix))
        SNLogger.debug(f"{psf_matrix.shape} psf matrix shape")
    else:
        psf_matrix = prebuilt_psf_matrix
        SNLogger.debug(f"Using prebuilt PSF matrix of shape {psf_matrix.shape}")

    if prebuilt_sn_matrix is not None:
        sn_matrix = prebuilt_sn_matrix
        SNLogger.debug(f"Using prebuilt SN matrix of shape {sn_matrix.shape}")

    # Add in the supernova images to the matrix in the appropriate location
    # so that it matches up with the image it represents.
    # All others should be zero.

    # Get the weights

    if weighting:
        wgt_matrix = get_weights(cutout_image_list, diaobj.ra, diaobj.dec, gaussian_var=gaussian_var,
                                 cutoff=cutoff, error_floor=error_floor,
                                 allowed_pixel_flags=allowed_pixel_flags)
    else:
        wgt_matrix = np.ones(psf_matrix.shape[0])

    galaxy_psfclass = Config.get().value("photometry.campari.psf.galaxy_class")
    sn_psfclass = Config.get().value("photometry.campari.psf.transient_class")
    if save_model:
        psf_matrix_path = pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) \
            / f"psf_matrix_{galaxy_psfclass}_{diaobj.name}_{num_total_images}_images{psf_matrix.shape[1]}_points.npy"
        np.save(psf_matrix_path, psf_matrix)

        sn_matrix_path = pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) \
            / f"sn_matrix_{sn_psfclass}_{diaobj.name}_{num_total_images}_images.npy"
        np.save(sn_matrix_path, sn_matrix)

        SNLogger.debug(f"Saved PSF matrix to {psf_matrix_path}")
        SNLogger.debug(f"Saved SN matrix to {sn_matrix_path}")

    images, err, sn_matrix, wgt_matrix =\
        prep_data_for_fit(cutout_image_list, sn_matrix, wgt_matrix, diaobj)
    # Combine the background model and the supernova model into one matrix.

    psf_matrix = np.hstack([psf_matrix, sn_matrix])

    # Calculate amount of the PSF cut out by setting a distance cap
    test_sn_matrix = np.copy(sn_matrix)
    test_sn_matrix[np.where(wgt_matrix == 0), :] = 0
    SNLogger.debug(f"SN PSF Norms Pre Distance Cut:{np.sum(sn_matrix, axis=0)}")
    SNLogger.debug("SN PSF Norms Post Distance Cut:"
                   f"{np.sum(test_sn_matrix, axis=0)}")

    # this is where the hstack was before

    banner("Solving Photometry")

    mjd = np.array([im.mjd for im in cutout_image_list])
    num_pre_transient_images = np.sum(mjd < diaobj.mjd_start)
    num_post_transient_images = np.sum(mjd > diaobj.mjd_end)

    # These if statements can definitely be written more elegantly.
    if not make_initial_guess:
        x0test = np.zeros(psf_matrix.shape[1])

    if subtract_background_method == "fit":
        x0test = np.concatenate([x0test, np.zeros(num_total_images)], axis=0)

    SNLogger.debug(f"shape psf_matrix: {psf_matrix.shape}")
    SNLogger.debug(f"psf matrix size: {sys.getsizeof(psf_matrix) / 1e6:.4f} MB")
    SNLogger.debug(f"shape wgt_matrix: {wgt_matrix.reshape(-1, 1).shape}")
    SNLogger.debug(f"wgt matrix size: {sys.getsizeof(wgt_matrix) / 1e6:.4f} MB")
    SNLogger.debug(f"image shape: {images.shape}")
    SNLogger.debug(f"images size: {sys.getsizeof(images) / 1e6:.4f} MB")

    wgt_matrix = np.sqrt(wgt_matrix)
    lsqr = sp.linalg.lsqr(psf_matrix * wgt_matrix.reshape(-1, 1),
                            images * wgt_matrix, atol=1e-12, x0=x0test,
                            btol=1e-12, iter_lim=300000, conlim=1e10)
    X, istop, itn, r1norm = lsqr[:4]
    SNLogger.debug(f"Stop Condition {istop}, iterations: {itn}," +
                    f"r1norm: {r1norm}")

    flux = X[-num_detect_images:] if num_detect_images > 0 else None

    w2 = wgt_matrix ** 2
    inv_cov = (psf_matrix * w2[:, np.newaxis]).T @ psf_matrix

    try:
        cov = np.linalg.inv(inv_cov)
    except LinAlgError:
        cov = np.linalg.pinv(inv_cov, rtol=None, hermitian=True)

    if num_detect_images > 0:
        SNLogger.debug(f"flux: {np.array2string(flux, separator=', ')}")
    sigma_flux = np.sqrt(np.diag(cov)[-num_detect_images:]) if num_detect_images > 0 else None

    SNLogger.debug(f"sigma flux: {sigma_flux}")

    # Using the values found in the fit, construct the model images.
    pred = X * psf_matrix
    model_images = np.sum(pred, axis=1)

    galaxy_only_model_images = np.sum(X[:-num_detect_images] * psf_matrix[:, :-num_detect_images], axis=1) \
        if num_detect_images > 0 else np.sum(X * psf_matrix, axis=1)

    # Object location on each whole SCA, aligned with cutout_image_list.
    all_sca_xs, all_sca_ys = map(list, zip(*[wcs.world_to_pixel(diaobj.ra, diaobj.dec)
                                             for wcs in whole_sca_wcs_list]))

    lightcurve_model = campari_lightcurve_model(
            flux=flux, sigma_flux=sigma_flux, images=images, model_images=model_images,
            ra_grid=ra_grid, dec_grid=dec_grid, wgt_matrix=wgt_matrix,
            galaxy_only_model_images=galaxy_only_model_images,
            LSB=LSB, best_fit_model_values=X, sca_x_locations=all_sca_xs,
            sca_y_locations=all_sca_ys,
            cutout_image_list=cutout_image_list, galaxy_images=np.array(galaxy_images), noise_maps=np.array(noise_maps),
            diaobj=diaobj, object_type=object_type, sky_background=sky_background,
            pre_transient_images=num_pre_transient_images,
            post_transient_images=num_post_transient_images,
            original_zpts=original_zpts, common_zpt=common_zpt
        )

    return lightcurve_model
