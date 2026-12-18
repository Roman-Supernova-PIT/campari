# Standard Library
import os
import pathlib
import tempfile
from types import SimpleNamespace

# Common Library
import numpy as np
import pandas as pd
import pytest

# SNPIT
from campari.campari_runner import campari_runner
from campari.tests.test_campari import compare_lightcurves
from campari.run_one_object import run_one_object
from campari.utils import campari_lightcurve_model
from snappl.diaobject import DiaObject
from snappl.image import FITSImageStdHeaders
from snappl.imagecollection import ImageCollection
from snappl.config import Config
from snappl.logger import SNLogger
from snappl.provenance import Provenance
ROMAN_IMAGE_SIZE = 4088  # Roman images are 4088x4088 pixels (4096 minus 4 on each edge)


def create_default_test_args(cfg):
    test_args = SimpleNamespace()

    test_args.filter = "Y106"
    test_args.max_no_transient_images = 24
    test_args.max_transient_images = 24
    test_args.image_selection_start = None
    test_args.image_selection_end = None
    test_args.object_type = "SN"
    test_args.fast_debug = False
    test_args.save_model = False
    test_args.prebuilt_static_model = None
    test_args.prebuilt_transient_model = None
    test_args.diaobject_name = None
    test_args.diaobject_id = None
    test_args.img_list = None
    test_args.img_glob = None
    test_args.diaobject_collection = "ou24"
    test_args.transient_start = None
    test_args.transient_end = None
    test_args.nprocs = 10
    test_args.ra = None
    test_args.dec = None
    test_args.image_collection = "snpitdb"
    test_args.image_collection_basepath = None
    test_args.image_collection_subset = "threefile"

    test_args.diaobject_position_provenance_tag = None
    test_args.diaobject_position_process = None
    test_args.diaobject_provenance_tag = None
    test_args.diaobject_process = None

    test_args.image_provenance_tag = None
    test_args.image_process = None
    test_args.ltcv_provenance_tag = None
    test_args.ltcv_process = None
    test_args.create_ltcv_provenance = False
    test_args.save_to_db = False
    test_args.add_truth_to_lc = False
    test_args.skip_common_zpting = False

    config = cfg

    test_args.size = config.value("photometry.campari.cutout_size")
    test_args.method = config.value("photometry.campari.method")
    test_args.make_initial_guess = config.value("photometry.campari.make_initial_guess")
    test_args.subtract_background_method = config.value("photometry.campari.subtract_background_method")
    test_args.weighting = config.value("photometry.campari.weighting")
    test_args.pixel = config.value("photometry.campari.pixel")
    test_args.fetch_SED = config.value("photometry.campari.fetch_SED")
    test_args.initial_flux_guess = config.value("photometry.campari.initial_flux_guess")
    test_args.spacing = config.value("photometry.campari.grid_options.spacing")
    test_args.percentiles = config.value("photometry.campari.grid_options.percentiles")
    test_args.grid_type = config.value("photometry.campari.grid_options.type")
    test_args.param_grid = None
    test_args.config = None
    test_args.observation_id_list = None
    test_args.SED_file = None
    test_args.allowed_pixel_flags = "0"

    test_args.find_obj_prov_tag = None
    test_args.find_obj_process = None
    test_args.get_collection_prov_tag = None
    test_args.get_collection_process = None
    test_args.obj_pos_prov_tag = None
    test_args.obj_pos_process = None
    return test_args


def test_runner_init(cfg):
    test_args = create_default_test_args(cfg)
    runner = campari_runner(**vars(test_args))
    assert isinstance(runner, campari_runner)
    assert runner.band == test_args.filter
    assert runner.max_no_transient_images == test_args.max_no_transient_images
    assert runner.max_transient_images == test_args.max_transient_images
    assert runner.image_selection_start == test_args.image_selection_start
    assert runner.image_selection_end == test_args.image_selection_end
    assert runner.object_type == test_args.object_type
    assert runner.fast_debug == test_args.fast_debug
    assert runner.diaobject_name == test_args.diaobject_name
    assert runner.img_list == test_args.img_list
    assert runner.diaobject_collection == test_args.diaobject_collection
    assert runner.transient_start == test_args.transient_start
    assert runner.transient_end == test_args.transient_end
    assert runner.ra == test_args.ra
    assert runner.dec == test_args.dec

    # Check that the config is set correctly
    assert isinstance(runner.cfg, Config)


def test_get_exposures_fetch(cfg):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782
    test_args.image_collection = "ou2024"

    runner = campari_runner(**vars(test_args))
    diaobj = DiaObject.find_objects(name=1, ra=7.731890048839705, dec=-44.4589649005717, collection="manual")[0]
    diaobj.mjd_start = 62654.0
    diaobj.mjd_end = 62958.0
    image_list = runner.get_exposures(diaobj)

    compare_table = np.load(pathlib.Path(__file__).parent / "testdata/findallexposures.npy", allow_pickle=True)

    compare_table = pd.DataFrame(compare_table, columns=["pointing", "sca", "date", "filter",
                                                         "detected", "observation_id"])

    argsort = np.argsort(compare_table["date"])
    compare_table = compare_table.iloc[argsort]

    mjd_list = [a.mjd for a in image_list]
    order = np.argsort(mjd_list)
    mjd_list = np.array(mjd_list)[order]

    np.testing.assert_array_equal(mjd_list, compare_table["date"])
    regression_sca = np.array([a.sca for a in image_list])[order]
    SNLogger.debug(f"Regression SCA: {regression_sca}")
    regression_observation_id = np.array([a.observation_id for a in image_list])[order]
    SNLogger.debug(f"Regression observation_id: {regression_observation_id}")
    np.testing.assert_array_equal(regression_sca, compare_table["sca"])
    np.testing.assert_array_equal(regression_observation_id, compare_table["observation_id"])

# ### Now try with an image list


def test_get_exposures_with_img_list(cfg):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782
    test_args.image_collection = "ou2024"
    test_args.object_collection = "ou24"
    test_args.SNID = 20172782
    test_args.img_list = pathlib.Path(__file__).parent / "testdata/test_imagelists/test_image_list.csv"
    runner = campari_runner(**vars(test_args))
    ra = 7.551093401915147
    dec = -44.80718106491529  # These are the coords of the transient in the regression test
    diaobj = DiaObject.find_objects(name=20172782, ra=ra, dec=dec, collection="manual")[0]
    diaobj.mjd_start = 62654.0
    diaobj.mjd_end = 62958.0

    runner.get_exposures(diaobj=diaobj)
    columns = ["observation_id", "sca"]
    observation_id_list = [im.observation_id for im in runner.image_list]
    compare_list = pd.read_csv(test_args.img_list, names=columns)["observation_id"].astype(str).tolist()
    # Note, the above type conversion is necessary because even when saving numbers as strings to
    # the CSV, pandas will read them in as integers if they look like integers, which causes the test to fail
    # when comparing to the observation_id_list which is a list of strings.
    # I tried saving the observation IDs in the CSV with quotes around them to force them to be read in as strings,
    # but that didn't work, so I am doing this type conversion instead. Since I don't treat them as integers
    # anywhere, this should not matter.
    recovered_set = set(observation_id_list)
    compare_set = set(compare_list)
    np.testing.assert_equal(recovered_set, compare_set, "The set of observation IDs recovered from the image list "
                            "does not match the set of observation IDs in the image list file.")


@pytest.mark.parametrize("nprocs", [1, 2])
def test_prune_images_ra_dec(cfg, nprocs):
    # same as the above test, which does use prune images. Now we'll check that if I give a different RA/Dec,
    # or band, it will get rid of the images that don't match.
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782
    test_args.image_collection = "ou2024"
    test_args.object_collection = "ou24"
    test_args.SNID = 20172782
    test_args.nprocs = nprocs
    test_args.img_list = pathlib.Path(__file__).parent / "testdata/test_imagelists/test_image_list.csv"

    runner = campari_runner(**vars(test_args))
    ra = 1
    dec = 2  # Nonsense ra/dec
    diaobj = DiaObject.find_objects(name=20172782, ra=ra, dec=dec, collection="manual")[0]
    diaobj.mjd_start = 62654.0
    diaobj.mjd_end = 62958.0
    with pytest.raises(ValueError, match="No images in the given image list or paths matched the requested band"):
        image_list = runner.get_exposures(diaobj=diaobj)
        runner.call_run_one_object(diaobj, image_list, None)


def test_get_exposures_with_img_glob(cfg):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782
    # Now we test getting images from globbing paths.
    test_args.img_list = None
    test_args.image_collection = "manual_rdm"
    test_args.image_collection_subset = None
    test_args.image_collection_basepath = str(cfg.value("photometry.test_data") + "/sample_asdf_data/")
    SNLogger.debug(cfg.value("photometry.test_data"))
    test_args.img_glob = str(cfg.value("photometry.test_data") + "/sample_asdf_data/*.asdf")
    runner = campari_runner(**vars(test_args))
    ra = 79.92140774911647
    dec = 30.03559210999971  # this is the center of the one asdf image we have
    diaobj = DiaObject.find_objects(name=20172782, ra=ra, dec=dec, collection="manual")[0]
    runner.get_exposures(diaobj=diaobj)
    mjd_list = [im.mjd for im in runner.image_list]
    compare_list = [60627.500299]
    np.testing.assert_allclose(np.array(mjd_list), np.array(compare_list), rtol=1e-5, err_msg="The set of MJDs "
    "recovered from globbing does not match the expected set of MJDs.")

    # Unfortunately, directly globbing an input path doesn't work with FITS. This is because FITS files in snappl are
    # either A.) Treated as ManualFITSImages which have essentially no reliable header info, so
    # we can't get things like MJD, so they are not very useful for campari. B.) It could be
    # treated as FITSImageStdHeaders, but this requires the data to be following a convention
    # where the data is stored in a _data, _noise, and _image files, and the logic for figuring
    # out how to glob for these when the user might pass an entire path or just a root is
    # a bit of a hassle for when I am only using this on ASDF images anyway, so I may implement it
    # later but it's not worth it for now. Here we check that trying this with fits images raises
    # an error.
    test_args.img_glob = "/photometry_test_data/sample_fits_data/*.fits"
    test_args.image_collection = "manual_fits"
    with pytest.raises(ValueError, match="Cannot provide img_glob"):
        runner = campari_runner(**vars(test_args))
        runner.get_exposures(diaobj=diaobj)


@pytest.mark.parametrize("nprocs", [1, 2])
def test_prune_images_band(cfg, nprocs):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782
    test_args.nprocs = nprocs
    # Now we test getting images from globbing paths.
    test_args.img_list = None
    test_args.image_collection = "manual_rdm"
    test_args.image_collection_subset = None
    test_args.image_collection_basepath = str(cfg.value("photometry.test_data") + "/sample_asdf_data/")
    SNLogger.debug(cfg.value("photometry.test_data"))
    test_args.img_glob = str(cfg.value("photometry.test_data") + "/sample_asdf_data/*.asdf")
    test_args.filter = "F184"  # Intentionally give the wrong band
    runner = campari_runner(**vars(test_args))

    ra = 79.92140774911647
    dec = 30.03559210999971  # this is the center of the one asdf image we have
    diaobj = DiaObject.find_objects(name=20172782, ra=ra, dec=dec, collection="manual")[0]
    with pytest.raises(ValueError, match="No images in the given image list or paths matched the requested band"):
        image_list = runner.get_exposures(diaobj=diaobj)
        runner.call_run_one_object(diaobj, image_list, None)


def test_parse_img_list(cfg):
    # More advanced globbing tests, as per MWV's suggestion.
    test_args = create_default_test_args(cfg)
    test_args.image_collection = "manual_rdm"
    globtions = ["a/b/", "a/b/c/", "a/b/c/*.asdf", "a/b/c/*[!.txt]", "a/b/c/*"]
    truth = [[], [], ["B"], ["A", "B"], ["A", "B", "C"]]

    with tempfile.TemporaryDirectory() as tmpdirname:
        test_args.image_collection_basepath = os.path.join(tmpdirname, "a/b/c")
        # Create a directory with files
        os.makedirs(os.path.join(tmpdirname, "a"), exist_ok=True)
        os.makedirs(os.path.join(tmpdirname, "a/b"), exist_ok=True)
        os.makedirs(os.path.join(tmpdirname, "a/b/c"), exist_ok=True)
        open(os.path.join(tmpdirname, "a/b/c/A.fits"), "w").close()
        open(os.path.join(tmpdirname, "a/b/c/B.asdf"), "w").close()
        open(os.path.join(tmpdirname, "a/b/c/C.txt"), "w").close()
        for i, globtion in enumerate(globtions):
            glob_path = os.path.join(tmpdirname, globtion)
            test_args.img_glob = glob_path
            runner = campari_runner(**vars(test_args))
            runner.img_list = runner.parse_img_list()
            runner.img_list = [str(im.path) for im in runner.img_list]
            assert len(runner.img_list) == len(truth[i]), f"For glob pattern {globtion}," + \
                f" expected {len(truth[i])} files but found {len(runner.img_list)}."
            for letter in truth[i]:
                assert any(letter in path for path in runner.img_list), f"For glob pattern {globtion}," + \
                f" expected to find file with letter {letter} but did not find it."
                f" I only found: {[im for im in runner.img_list]}."


@pytest.mark.requires_truth
def test_get_SED_list(cfg):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "ou24"
    test_args.diaobject_name = 20172782

    img = FITSImageStdHeaders(
        header=None,
        path="/dev/null",
        data=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
        noise=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
        flags=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
    )
    img.mjd = 62535.424
    img.band = "Y106"
    image_list = [img]

    orig_fetch_sed = cfg.value("photometry.campari.fetch_SED")

    try:

        #  I am about to do a bad thing BUT ROB SAID I COULD
        # Essentially, this needs to be edited because the regression tests set this to False for the python instance
        # which causes this test to fail if you try to run all of the tests at once.
        cfg._static = False
        cfg.set_value("photometry.campari.fetch_SED", True)
        cfg._static = True
        # phrosty sets a precedent for my heinous sin:
        # https://github.com/Roman-Supernova-PIT/phrosty/blob/54db2040feff7c183dfb9955904e957f5122f5ac/phrosty/tests/conftest.py#L37

        test_args.object_type = "SN"

        runner = campari_runner(**vars(test_args))
        sedlist = runner.get_sedlist(test_args.diaobject_name, image_list)
        assert len(sedlist) == 1, "The length of the SED list is not 1"
        sn_lam_test = np.load(pathlib.Path(__file__).parent / "testdata/sn_lam_test.npy")
        np.testing.assert_allclose(sedlist[0]._spec.x, sn_lam_test, atol=1e-7)
        sn_flambda_test = np.load(pathlib.Path(__file__).parent / "testdata/sn_flambda_test.npy")
        np.testing.assert_allclose(sedlist[0]._spec.f, sn_flambda_test, atol=1e-7)
    finally:
        # If it finishes or if something fails, restore the config value.
        cfg._static = False
        cfg.set_value("photometry.campari.fetch_SED", orig_fetch_sed)
        cfg._static = True


def test_build_and_save_lc(cfg, overwrite_meta):
    test_args = create_default_test_args(cfg)
    test_args.diaobject_collection = "manual"
    test_args.diaobject_name = 20172782

    runner = campari_runner(**vars(test_args))

    flux = np.array([1.0, 2.0, 3.0])
    sigma_flux = np.array([0.1, 0.2, 0.3])
    images = None
    model_images = None
    exposures = pd.DataFrame(data={"date": [1.0, 2.0, 3.0], "filter": ["Y106", "Y106", "Y106"],
                                   "detected": [True, True, True],
                                   "observation_id": ["1", "1", "1"], "sca": [1, 1, 1], "x": [0, 0, 0], "y": [0, 0, 0],
                                   "x_cutout": [0, 0, 0], "y_cutout": [0, 0, 0]})

    # Getting a WCS to use
    observation_id = "5934"
    sca = 3
    band = "Y106"
    img_collection = ImageCollection()
    img_collection = img_collection.get_collection("ou2024")
    snappl_image = img_collection.get_image(observation_id=observation_id, sca=sca, band=band)
    sca_x_locations = np.array([13848.53434095, 13848.53434095, 13848.53434095])
    sca_y_locations = np.array([9543.53719937, 9543.53719937, 9543.53719937])

    wcs = snappl_image.get_wcs()

    image_list = []
    cutout_image_list = []

    for i in range(len(exposures["date"])):
        img = FITSImageStdHeaders(
            header=None,
            path="/dev/null",
            data=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
            noise=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
            flags=np.zeros((ROMAN_IMAGE_SIZE, ROMAN_IMAGE_SIZE)),
        )
        img.mjd = exposures["date"][i]
        img.band = exposures["filter"][i]
        img.observation_id = exposures["observation_id"][i]
        img.sca = exposures["sca"][i]
        img._wcs = wcs
        image_list.append(img)
        cutout_image_list.append(img)

    ra_grid = np.array([1, 2, 3])
    dec_grid = np.array([1, 2, 3])
    wgt_matrix = None
    LSB = 19.0
    best_fit_model_values = np.array([0] * 16, dtype=float)
    sim_lc = None
    ra = 7.731890048839705
    dec = -44.4589649005717

    lc_model = campari_lightcurve_model(flux=flux, sigma_flux=sigma_flux, images=images, model_images=model_images,
                                        image_list=image_list, cutout_image_list=cutout_image_list, ra_grid=ra_grid,
                                        dec_grid=dec_grid,
                                        wgt_matrix=wgt_matrix, LSB=LSB, sky_background=np.zeros(len(flux)),
                                        best_fit_model_values=best_fit_model_values,
                                        sim_lc=sim_lc, sca_x_locations=sca_x_locations, sca_y_locations=sca_y_locations)

    diaobj = DiaObject.find_objects(name=test_args.diaobject_name, ra=ra, dec=dec, collection="manual")[0]
    diaobj.mjd_start = -np.inf
    diaobj.mjd_end = np.inf

    upstreams = []
    runner.cam_prov = Provenance(
        process="campari",
        major=0,
        minor=42,
        params=cfg,
        keepkeys=["photometry.campari"],
        omitkeys=None,
        upstreams=upstreams,
    )

    output_dir = pathlib.Path(cfg.value("photometry.campari_io.output_dir"))
    filename = "20172782_Y106_ou24psf_slow_lc.ecsv"
    filepath = output_dir / filename
    filepath.unlink(missing_ok=True)
    # Note, the above should not be necessary because I have overwrite set to True. However I think something is broken
    # in snappl, so I am making this temporary change to pre-delete the file so tests pass
    runner.build_and_save_lightcurve(diaobj, lc_model)

    assert filepath.exists(), f"Lightcurve file {filename} was not created."

    compare_lightcurves(filepath, pathlib.Path(__file__).parent / "testdata/test_build_lc.ecsv",
                        overwrite_meta=overwrite_meta)
    if overwrite_meta:
        SNLogger.debug("Overwrote metadata in test_build_and_save_lc so I am rerunning this test.")
        test_build_and_save_lc(cfg, overwrite_meta=False)


@pytest.mark.parametrize("grid_type, object_type, require, mjd_start, should_raise", [
    ("regular", "SN", True, 5.0, True),
    ("regular", "SN", True, 15.0, False),  # the first image is before the transient
    ("regular", "SN", False, 5.0, False),  # --max_no_transient_images 0
    ("none", "SN", True, 5.0, False),  # no galaxy model to be degenerate with
    ("regular", "star", True, 5.0, False),
])
def test_no_non_detection_images(monkeypatch, grid_type, object_type, require, mjd_start, should_raise):
    class PastTheCheck(Exception):
        pass

    def stop(*args, **kwargs):
        raise PastTheCheck

    images = [SimpleNamespace(mjd=mjd, noise=None, get_wcs=lambda: None) for mjd in (10.0, 20.0, 1.0)]
    # The last image is outside the window, but does not contain the object, so it does not count.
    cutouts = images[:2] + [None]
    monkeypatch.setattr("campari.run_one_object.construct_images",
                        lambda *args, **kwargs: (cutouts, images, [0.0, 0.0, None], None, None))
    monkeypatch.setattr("campari.run_one_object.Config.get", stop)  # the first thing called after the check
    diaobj = SimpleNamespace(name="test", mjd_start=mjd_start, mjd_end=30.0)
    expected = pytest.raises(ValueError, match="No non-detection images") if should_raise \
        else pytest.raises(PastTheCheck)
    with expected:
        run_one_object(diaobj=diaobj, object_type=object_type, image_list=images, band="F184", grid_type=grid_type,
                       nprocs=1, require_no_transient_images=require)
