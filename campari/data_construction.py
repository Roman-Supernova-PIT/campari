# Standard Library
import warnings

import sys

# Common Library
from astropy.utils.exceptions import AstropyWarning
from erfa import ErfaWarning
import crds
import multiprocessing
import numpy as np
from photutils.background import LocalBackground, MedianBackground
from astropy.nddata import NoOverlapError
import roman_datamodels.datamodels as rdm


# SN-PIT
from snappl.imagecollection import ImageCollection
from snappl.logger import SNLogger

# Campari
from campari.utils import (calculate_background_level, print_mem)

# This supresses a warning because the Open Universe Simulations dates are not
# FITS compliant.
warnings.simplefilter("ignore", category=AstropyWarning)
# Because the Open Universe Sims have dates from the future, we supress a
# warning about using future dates.
warnings.filterwarnings("ignore", category=ErfaWarning)

# Global variables
huge_value = 1e32
# Roman DQ bits, see https://github.com/spacetelescope/roman_datamodels/blob/main/src/roman_datamodels/dqflags.py
DO_NOT_USE = 1
JUMP_DET = 4

_construct_images_shared_list = None


def _construct_one_image_worker(indx, ra, dec, band, size, truth, subtract_background_method, common_zpt,
                                dumo=False):
    """Wrapper that pulls the image from a module-level global to avoid pickling it.
    As it turns out, something about ASDF images means their data tree can't be pickled.
    To avoid this, this worker function pulls the image from a global variable that is
    set before forking the processes, so that the image itself doesn't need to be pickled."""
    image = _construct_images_shared_list[indx]
    return construct_one_image(
        indx=indx, image=image, ra=ra, dec=dec, size=size, band=band,
        truth=truth, subtract_background_method=subtract_background_method,
        common_zpt=common_zpt, dumo=dumo
    )


def add_dumo(image):
    """Replace the data of a full (not cutout) roman datamodel image, in memory, with data + dumo.

    The L2 "dumo" array is the uniformly weighted minus the optimally weighted ramp slope, so data + dumo is the
    uniformly weighted slope. snappl multiplies the data by the CRDS pixel area map, so dumo is too. The noise is
    left alone: it is still that of the optimally weighted slope. Pixels with a non-finite dumo are flagged
    DO_NOT_USE. JUMP_DET pixels must not be used with data + dumo (that slope has no jump rejection); they are
    masked in construct_one_image (background) and get_weights (fit).

    Inputs:
    image: snappl.image.RomanDatamodelImage object, modified in place.
    """
    if not hasattr(image, "_with_dm"):
        raise TypeError(f"dumo needs roman datamodel images, not {type(image).__name__}")
    data, _, flags = image.get_data(which="all", cache=True)
    with image._with_dm() as dm:
        if "dumo" not in dm:
            raise ValueError(f"{image.full_filepath} has no dumo array")
        dumo = np.array(dm.dumo, dtype=data.dtype)
        area_name = crds.getreferences(dm.get_crds_parameters(), reftypes=["area"], observatory="roman")["area"]
    with rdm.open(area_name) as area:
        dumo *= np.array(area.data)
    bad = ~np.isfinite(dumo)
    dumo[bad] = 0
    flags = flags.copy()
    flags[bad] |= DO_NOT_USE
    image.data = data + dumo
    image.flags = flags


def _prefetch_crds_references(image_list, band, reftypes=("area",)):
    """Make sure the CRDS reference files the workers need are in the local cache.

    snappl's RomanDatamodelImage.get_data calls crds.getreferences, which downloads any
    reference file that isn't cached. When several pool workers need the same uncached
    file at once, one downloads it and the others give up waiting for the CRDS lock
    after 5 seconds. CRDS then hands back the path to a file that doesn't exist yet,
    and the worker crashes with FileNotFoundError. Resolving the references here,
    serially in the parent process before forking, means every file is downloaded
    exactly once and is already on disk when the workers ask for it.

    Inputs:
    image_list: list of snappl.image.Image objects. Images that aren't roman
        datamodel images (i.e. don't need CRDS) are skipped.
    band: str, the band being fit. Images in other bands are skipped, since
        construct_one_image skips them too.
    reftypes: iterable of str, the CRDS reference types to fetch.
    """
    n_checked = 0
    for indx, image in enumerate(image_list):
        if not hasattr(image, "_with_dm"):
            continue
        if image.band[1:] != band[1:]:  # Ignore letter, as construct_one_image does
            continue
        try:
            with image._with_dm() as dm:
                crds.getreferences(dm.get_crds_parameters(), reftypes=list(reftypes), observatory="roman")
            n_checked += 1
        except Exception as e:
            # Don't fail here; if the reference really can't be had, the worker will
            # raise a clearer error when it tries to use it.
            SNLogger.warning(f"Could not pre-fetch CRDS references {list(reftypes)} for image {indx}: {e}")
    SNLogger.debug(f"Pre-fetched CRDS references {list(reftypes)} for {n_checked} images")


def construct_images(image_list, diaobj, size, band, subtract_background_method=True, nprocs=1,
                    skip_common_zpting=False, dumo=False):
    """Constructs the array of Roman images in the format required for the
    linear algebra operations.

    Inputs:
    image_list: list of snappl.image.Image objects, the images to be used.
    diaobj: snappl.diaobj.DiaObj object, the Difference Imaging Object to find images for.
    size: int, the size of the cutout to be made (size x size)
    subtract_background_method: str, the method used to calculate the background to be removed.
        - If "fit", the background level is fit as a free parameter in the forward modelling.
        - If "calc" or "calculate", the background level is calculated using photutils.
        - If it is any other string, it is assumed that this is a column name in the
        fits header that the background level is stored in.
    nprocs: int, the number of processors to use for parallel processing.
    dumo: bool, if True use data + dumo instead of data; see add_dumo.

    Returns:
    cutout_image_list: list of snappl.image.Image objects, cutouts on the
                       object location.
    image_list: list of snappl.image.Image objects of the entire SCA.

    """
    ra = diaobj.ra
    dec = diaobj.dec
    truth = "simple_model"

    bgflux = []
    cutout_image_list = []

    results = []

    SNLogger.debug(f"subtract_background_method: {subtract_background_method}")

    if skip_common_zpting:
        common_zpt = None
        original_zpts = None
    else:
        common_zpt = 31.4
        SNLogger.debug(f"Using common zeropoint of {common_zpt} for all images to work in AB mags.")
        original_zpts = np.array([i.get_zeropoint() for i in image_list])

    if nprocs > 1:
        # Create a global list of images to pull from so that they need to be pickled
        # before they are given to the workers because ASDF images can't be pickled.
        global _construct_images_shared_list
        _construct_images_shared_list = image_list
        SNLogger.debug(f"Using {nprocs} processes for model building")
        # Download any missing CRDS reference files before forking, so that workers
        # don't race each other to download the same file.
        _prefetch_crds_references(image_list, band)
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(nprocs) as pool:
            for indx, image in enumerate(image_list):
                results.append(
                    pool.apply_async(
                        _construct_one_image_worker,
                        args=(indx, ra, dec, band, size, truth, subtract_background_method, common_zpt, dumo)))
            pool.close()
            pool.join()
    else:
        for indx, image in enumerate(image_list):
            SNLogger.debug(f"Constructing cutout for image {indx + 1} of {image}")
            results.append(construct_one_image(indx=indx, image=image, band=band,
                                               ra=ra, dec=dec, size=size, truth=truth,
                                               subtract_background_method=subtract_background_method,
                                               common_zpt=common_zpt, dumo=dumo))
    for r in results:
        if nprocs > 1:
            res = r.get()
        else:
            res = r
        cutout_image_list.append(res[0])
        bgflux.append(res[1])

    return cutout_image_list, image_list, bgflux, original_zpts, common_zpt


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _adjust_zeropoint(image, common_zpt):
    """Adjusts the zeropoint of the image to a common zeropoint.

    Inputs:
    image: snappl.image.Image object, the image to be adjusted.
    common_zpt: float, the common zeropoint to adjust to.

    Returns:
    image: snappl.image.Image object, the adjusted image.
    mult: float, the factor the image data and noise were multiplied by.
    """
    current_zpt = image.get_zeropoint()
    SNLogger.debug(f"Called get zeropoint on a {type(image)} object, got {current_zpt}")
    """
    The zeropoint is defined by m = -2.5 * log10(counts) + zp, i.e. zp is the
    magnitude of a source that produces one count. A given source has a fixed
    magnitude m, so its pixel counts under the current and new zeropoints obey:
    -2.5 * log10(c_current) + zp_current = -2.5 * log10(c_new) + zp_new
    log10(c_new) - log10(c_current) = (zp_new - zp_current) / 2.5
    c_new = c_current * 10^((zp_new - zp_current) / 2.5)
    A lower target zeropoint means each count carries more flux, so the pixel
    values must shrink.
    """
    if current_zpt is None:
        raise ValueError("Image has no valid zeropoint.")

    mult = np.power(10, (common_zpt - current_zpt) / 2.5)
    image.data *= mult
    image.noise *= mult
    SNLogger.debug(f"Adjusted image zeropoint from {current_zpt} to {common_zpt}."
    f" This is a {100 * (mult - 1):.2f}% change in flux.")
    return image, mult


def construct_one_image(indx=None, image=None, band=None, ra=None, dec=None, size=None, truth=None,
                        subtract_background_method=None, min_background_cutout_size=39, common_zpt=None,
                        dumo=False):
    """Constructs a single Roman image in the format required for the
    linear algebra operations. This is the function that is called in parallel
    by campari.data_construction.construct_images

    Inputs:
    image: snappl.image.Image object, the image to be used.
    indx: int, index of the image in the list.
    ra/dec: float, the RA and DEC of the SN
    size: int, the size of the cutout to be made (size x size)
    subtract_background_method: str, the method used to calculate the background to be removed.
        - If "fit", the background level is fit as a free parameter in the forward modelling.
        - If "calculate", the background level is calculated using photutils.
        - If it is any other string, it is assumed that this is a keyword name in the FITS header that the background
        level is stored in. If the keyword is not found, an error is raised.
    truth: str, either "truth" or "simple_model", whether to use truth images
        or OU2024 simple model images.
    min_background_cutout_size: int, the minimum size of the cutout to be used for background calculation.
        If the cutout is smaller than this size, a larger cutout will be used for background calculation, and
        then deleted.
    dumo: bool, if True use data + dumo instead of data (see add_dumo), and leave JUMP_DET pixels out of the
        background calculation.

    Returns:
    cutout_image: snappl.image.Image object, cutout on the object location.
    image: snappl.image.Image object of the entire SCA.

    """
    if band is None:
        raise ValueError("band must be specified.")
    if image.band[1:] != band[1:]:  # Ignore letter
        SNLogger.debug(f"Image band {image.band} does not match intended band {band}. Returning None")
        image.free()
        del image
        print_mem(f"after freeing full image {indx} ------------------")
        return None, None

    if dumo:
        add_dumo(image)

    try:
        image_cutout = image.get_ra_dec_cutout(ra, dec, size, mode="partial", fill_value=np.nan)
    except NoOverlapError:
        SNLogger.warning(f"Image {indx} does not overlap with the cutout region. Returning None.")
        image.free()
        del image
        print_mem(f"after freeing full image {indx} ------------------")
        return None, None
    num_nans = np.isnan(image_cutout.data).sum()
    if num_nans > 0:
        SNLogger.warning(
            f"Cutout contains {num_nans} NaN values, likely because the cutout is near the edge of the"
            " image. These will be given a weight of zero."
        )
        SNLogger.warning(f"Fraction of NaNs in cutout: {num_nans / size**2:.2%}")

    if truth == "truth":
        raise RuntimeError("Truth is broken.")
        # In the future, I'd like to manually insert an array of ones for
        # the error, or something.

    # If we are not fitting the background we subtract it here.
    # When subtract_background is False, we are including the background
    # level as a free parameter in our fit, so it should not be subtracted
    # here.
    bg = 0
    # Just on the off chance the cutout is not square.
    min_background_cutout_size = max(min_background_cutout_size, image_cutout.data.shape[0],
        image_cutout.data.shape[1])
    if is_number(subtract_background_method):
        bg = float(subtract_background_method)
        SNLogger.debug(f"Background from user input: {bg}")
    elif subtract_background_method == "calculate":
        if image_cutout.data.shape[0] < min_background_cutout_size or \
        image_cutout.data.shape[1] < min_background_cutout_size:
            # In test_campari.py, I found that the background subtraction is accurate to 0.1% only when using at least
            # a 39x39 region. If we want more accurate, this minimal value may need to be increased.
            SNLogger.info(
                f"Image cutout is smaller than {min_background_cutout_size}x{min_background_cutout_size} pixels. "
                f"Taking a {min_background_cutout_size}x{min_background_cutout_size} region for background calculation."
            )
            bg_cutout = image.get_ra_dec_cutout(ra, dec, min_background_cutout_size, mode="partial", fill_value=np.nan)
            background_calculation_data = bg_cutout.data
            background_calculation_flags = bg_cutout.flags
            SNLogger.debug(f"Background calculation cutout shape: {background_calculation_data.shape}")
            del bg_cutout
        else:
            background_calculation_data = image_cutout.data
            background_calculation_flags = image_cutout.flags

        bg_mask = (background_calculation_flags & (JUMP_DET | DO_NOT_USE)) != 0 if dumo else None
        bg = calculate_background_level(background_calculation_data, mask=bg_mask)

        if not is_number(bg):
            raise ValueError(f"Background calculation returned a non-numeric value: {bg}")
        SNLogger.debug(f"Calculated BG level of: {bg}")
    elif subtract_background_method == "fit":
        bg = 0

    elif subtract_background_method == "photutils_local":
        lb = LocalBackground(10, 20, MedianBackground())
        bg_mask = (image_cutout.flags & (JUMP_DET | DO_NOT_USE)) != 0 if dumo else None
        bg = lb(image_cutout.data, size // 2, size // 2, mask=bg_mask)
    else:
        SNLogger.debug(f"Trying to get background from header: {subtract_background_method}")
        bg = image_cutout.get_fits_header()[subtract_background_method] if \
            subtract_background_method in image_cutout.get_fits_header() else None
        if bg is None:
            raise ValueError(f"Could not find background level in header with keyword "
                             f"'{subtract_background_method}' for image {indx}.")
    # Changed this from _data to data
    image_cutout.data -= bg

    # Adjust to the common zeropoint only after subtracting the background, since bg (from the header, user
    # input, or a larger cutout of the full image) is in the image's original units.
    if common_zpt is None:
        SNLogger.warning("No common zeropoint could be determined, no zeropoint adjustment will be made.")
    else:
        image_cutout, mult = _adjust_zeropoint(image_cutout, common_zpt)
        bg = bg * mult
    try:
        image.free()  # Save memory
    except Exception as e:
        SNLogger.warning(f"Could not free image {indx} from memory: {e}")
    del image
    print_mem(f"after freeing full image {indx} ------------------")
    return image_cutout, bg


def prep_data_for_fit(images, sn_matrix, wgt_matrix, diaobj):
    """This function takes the data from the images and puts it into the form
    such that we can analytically solve for the best fit using linear algebra.

    n = total number of images
    s = image size (so the image is s x s)
    d = number of detection images

    Inputs:
    images: list of snappl Image objects. List of length n objects.
    sn_matrix: list of np arrays of SN models. List of length d of sxs arrays.
    wgt_matrix: list of np arrays of weights. List of length n of sxs arrays.

    Outputs:
    images: 1D array of image data. Length n*s^2
    err: 1D array of error data. Length n*s^2
    sn_matrix: A 2D array of SN models, with the SN models placed in the
                correct rows and columns, see comment below. Shape (n*s^2, n)
    wgt_matrix: 1D array of weights. Length n*s^2
    """
    SNLogger.debug("Prep data for fit")
    size_sq = images[0].image_shape[0] ** 2
    tot_num = len(images)

    det_num = len(sn_matrix)

    # Flatten into 1D arrays
    err = np.concatenate([im.noise.flatten() for im in images])
    image_data = np.concatenate([im.data.flatten() for im in images])

    # The final design matrix for our fit should have dimensions:
    # (total number of pixels in all images, number of model components)
    # Then, the first s^2 rows of the matrix correspond to the first image,
    # the next s^2 rows to the second image, etc.,  where s is the size of the
    # image. For the SN model, the flux in each image is ostensibly different.
    # Therefore we need a unique flux for each image, and we don't want the
    # flux of the supernova in one image to affect the flux in another image.
    # Therefore, we need to place the supernova model in the correct image
    # (i.e. the correct rows of the design matrix) and zero out all of the
    # others. We'll do this by initializing a matrix of zeros, and then filling
    # in the SN model in the correct place in the loop below:

    SNLogger.debug("sn_matrix shape before: " + str(np.array(sn_matrix).shape))
    psf_zeros = np.zeros((np.size(image_data), tot_num))
    for i in range(det_num):
        sn_index = tot_num - det_num + i  # We only want to edit SN columns.
        psf_zeros[
            (sn_index) * size_sq :   # Fill in rows s^2 * image number...
            (sn_index + 1) * size_sq,  # ... to s^2 * (image number + 1) ...
            sn_index,
        ] = sn_matrix[i]  # ...in the correct column.
    sn_matrix = np.vstack(psf_zeros)
    wgt_matrix = np.array(wgt_matrix)
    wgt_matrix = np.hstack(wgt_matrix)

    # Now handle masked pixels:
    wgt_matrix[np.isnan(image_data)] = 0
    image_data[np.isnan(image_data)] = 0
    err[np.isnan(err)] = huge_value  # Give a huge error to masked pixels.

    image_data_size = sys.getsizeof(image_data)
    SNLogger.debug(f"Memory usage of image_data: {image_data_size / 1e6:.2f} MB")

    sn_matrix_size = sys.getsizeof(sn_matrix)
    SNLogger.debug(f"Memory usage of sn_matrix: {sn_matrix_size / 1e6:.2f} MB")
    SNLogger.debug(f"sn_matrix shape after: {sn_matrix.shape}")

    return image_data, err, sn_matrix, wgt_matrix


def find_all_exposures(
    diaobj=None,
    band=None,
    maxbg=None,
    maxdet=None,
    truth="simple_model",
    image_selection_start=None,
    image_selection_end=None,
    image_collection="snpitdb",
    image_collection_subset=None,
    image_collection_basepath=None,
    dbclient=None,
    provenance_tag=None,
    process=None
):
    """This function finds all the exposures that contain a given supernova,
    and returns a list of them.

    Inputs:
    diaobj: snappl.diaobj.DiaObj object, the Difference Imaging Object to find images for.
    band: the band to consider
    maxbg: the maximum number of background images to consider
    maxdet: the maximum number of detected images to consider
    truth: If "truth" use truth images, if "simple_model" use simple model
            images. For Open Universe 2024 simulations only.
    image_selection_start, image_selection_end: floats, the first and last MJD of images to be used in the algorithm.
    image_collection: str, the source of the images to be used. If "ou2024", use the Open Universe 2024 images.
    image_collection_subset: str, subset argument provided to the image collection object to use for lookup.
    image_collection_basepath: str, the path to the images to be used. If given, will use these images
                     for image sources that require a base_path when using the ImageCollection object.
    dbclient: snappl.dbclient.DBClient object, the database client to use to query for images.
    provenance_tag: str, the provenance tag to use to find images.
    process: str, the process name to use to find images.

    """
    SNLogger.debug(f"Finding all exposures for diaobj {diaobj.mjd_start, diaobj.mjd_end, diaobj.ra, diaobj.dec}")
    SNLogger.debug(f"Using image collection: {image_collection}")
    SNLogger.debug(f"image_selection_start: {image_selection_start}")
    SNLogger.debug(f"image_selection_end: {image_selection_end}")
    transient_start = diaobj.mjd_start
    if transient_start is None and diaobj.mjd_discovery is not None:
        # From Sidecar, the start date is not known implicitly, (as in a real survey, we just know the discovery date).
        # In this case, we will assume that the transient could have started at discovery.
        transient_start = diaobj.mjd_discovery
    transient_end = diaobj.mjd_end
    ra = diaobj.ra
    dec = diaobj.dec

    # Database can't handle Nones
    temp_image_selection_start = 0 if image_selection_start is None else image_selection_start
    temp_image_selection_end = 1e30 if image_selection_end is None else image_selection_end
    temp_transient_start = 0 if transient_start is None else transient_start
    temp_transient_end = 1e30 if transient_end is None else transient_end

    SNLogger.debug(f"Using image collection: {image_collection}")
    SNLogger.debug(f"Using provenance tag: {provenance_tag}")
    SNLogger.debug(f"Using process: {process}")
    SNLogger.debug(f"db_client: {dbclient}")

    # Dehardcode the 3 file thing
    img_collection = ImageCollection().get_collection(collection=image_collection, provenance_tag=provenance_tag,
                                                      process=process, dbclient=dbclient,
                                                      subset=image_collection_subset,
                                                      base_path=image_collection_basepath)

    img_collection_prov = getattr(img_collection, "provenance", None)
    if (image_selection_start is None or transient_start > image_selection_start) and transient_start is not None:
        SNLogger.debug(f"Looking for Pre Transient images between {temp_image_selection_start}"
                       f" and {temp_transient_start}")
        pre_transient_images = img_collection.find_images(
            mjd_min=temp_image_selection_start, mjd_max=temp_transient_start, ra=ra, dec=dec, band=band,
        )
        SNLogger.debug(f"Found {len(pre_transient_images)}")
    else:
        pre_transient_images = []

    if (image_selection_end is None or transient_end < image_selection_end) and transient_end is not None:
        SNLogger.debug(f"Looking for Post Transient images between {temp_transient_end} and {temp_image_selection_end}")

        post_transient_images = img_collection.find_images(
            mjd_min=temp_transient_end, mjd_max=temp_image_selection_end, ra=ra, dec=dec, band=band,
        )
        SNLogger.debug(f"Found {len(post_transient_images)}")
    else:
        post_transient_images = []

    no_transient_images = pre_transient_images + post_transient_images
    SNLogger.debug(f"Looking for Transient images between {temp_transient_start} and {temp_transient_end}")
    transient_images = img_collection.find_images(
        mjd_min=temp_transient_start, mjd_max=temp_transient_end, ra=ra, dec=dec, band=band,
    )
    SNLogger.debug(f"Found {len(transient_images)} Transient images")

    no_transient_images = np.array(no_transient_images)
    transient_images = np.array(transient_images)
    if maxbg is not None:
        no_transient_images = no_transient_images[:maxbg]
    if maxdet is not None:
        transient_images = transient_images[:maxdet]
    all_images = np.hstack((transient_images, no_transient_images))
    SNLogger.debug(f"Found {len(all_images)} total images")

    return all_images, img_collection_prov
