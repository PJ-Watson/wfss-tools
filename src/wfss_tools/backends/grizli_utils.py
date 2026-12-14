"""Grizli-specific helpers for clustering, stacking beams, and beam PSFs."""

from copy import deepcopy

import numpy as np
from grizli import utils as grizli_utils
from grizli.model import GrismDisperser
from grizli.multifit import MultiBeam
from numpy.typing import ArrayLike
from tqdm import tqdm

from wfss_tools.imaging.psf import gen_stpsf
from wfss_tools.imaging.reproject import shift_and_accumulate_2d
from wfss_tools.utils import tqdm_disabled

__all__ = ["cluster_beams_centres", "gen_stacked_beams", "gen_psf"]


def cluster_beams_centres(
    mb: MultiBeam, beam_idxs: ArrayLike, dbscan_kwargs: dict | None = None
) -> list:
    """
    Perform DBSCAN clustering on beam detector center coordinates.

    Noisy (or unclustered) points are grouped into a single cluster,
    rather than being split into individual points (as the entire point of
    this function is to reduce the number of individual beams!).

    Parameters
    ----------
    mb : `grizli.multifit.MultiBeam`
        The original MultiBeam object containing the beam data.
    beam_idxs : ArrayLike
        List or array of beam indices to be clustered.
    dbscan_kwargs : dict | None, optional
        Keyword arguments to pass through to `sklearn.cluster.DBSCAN`.
        If ``None`` (default), uses ``{"eps": 5, "min_samples": 3}``.

    Returns
    -------
    list of numpy.ndarray
        A list of numpy arrays, where each array contains the beam indices
        grouped into a single spatial cluster.
    """

    from sklearn.cluster import DBSCAN

    if dbscan_kwargs is None:
        dbscan_kwargs = {"eps": 5, "min_samples": 3}

    beam_idxs = np.asarray(beam_idxs)

    # Detector coordinate centres
    detector_coords = np.array(
        [[mb.beams[b].beam.xc, mb.beams[b].beam.yc] for b in beam_idxs]
    )

    db = DBSCAN(**dbscan_kwargs).fit(detector_coords)
    labels = np.array(db.labels_)

    grouped_beam_idxs = [beam_idxs[labels == u] for u in np.unique(labels)]

    return grouped_beam_idxs


def gen_stacked_beams(
    mb: str | MultiBeam,
    pixfrac: float = 1.0,
    kernel: str = "square",
    dfillval: float = 0,
    fit_trace_shift: bool = False,
    trace_shift_kwargs: dict | None = None,
    cluster_beams: bool = False,
    dbscan_kwargs: dict | None = None,
    split_by_fwcpos: bool = True,
    **multibeam_kwargs,
) -> MultiBeam:
    """
    Stack individual beams with the same grism and blocking filter.

    This returns a "master" `~grizli.multifit.MultiBeam` object, with a
    single beam for each combination of grism orientation and blocking
    filter.

    Parameters
    ----------
    mb : str | `grizli.multifit.MultiBeam`
        The original MultiBeam object, or the location of the
        ``*beams.fits.`` file.
    pixfrac : float, optional
        The fraction by which input pixels are “shrunk” before being
        drizzled onto the output image grid, given as a real number
        between 0 and 1. This specifies the size of the footprint, or
        “dropsize”, of a pixel in units of the input pixel size. By
        default ``pixfrac=1.0``.
    kernel : str, optional
        The form of the kernel function used to distribute flux onto the
        separate output images, by default ``"square"``. The current
        options are ``"square"``, ``"point"``, ``"turbo"``,
        ``"gaussian"``, and ``"lanczos3"``.
    dfillval : float, optional
        The value to be assigned to output pixels that have zero weight,
        or that do not receive flux from any input pixels during
        drizzling. By default this is 0.
    fit_trace_shift : bool, optional
        Fit for a cross-dispersion offset before stacking the beams, using
        `~grizli.multifit.MultiBeam.fit_trace_shift()`. By default
        ``False``.
    trace_shift_kwargs : dict, optional
        Additional keyword arguments to pass through to
        `~grizli.multifit.MultiBeam.fit_trace_shift()` if used.
    cluster_beams : bool, optional
        Cluster the beams based on their detector position before
        stacking, using the DBSCAN algorithm. This can minimise residuals
        arising from the trace variation across the detector, at the cost
        of an increased number of stacked beams. By default ``False``.
    dbscan_kwargs : dict, optional
        Any additional parameters to pass through to
        `sklearn.cluster.DBSCAN`. By default ``dbscan_kwargs={"eps": 5,
        "min_samples": 3}``.
    split_by_fwcpos : bool, optional
        Split beams by the NIRISS filter wheel position angle, in addition
        to the blocking filter and grism. By default ``True``.
    **multibeam_kwargs : dict, optional
        Any additional parameters to pass through to
        `~grizli.multifit.MultiBeam` when loading the original object.

    Returns
    -------
    `~grizli.multifit.MultiBeam`
        The stacked multibeam object.
    """

    if dbscan_kwargs is None:
        dbscan_kwargs = {"eps": 5, "min_samples": 3}

    if trace_shift_kwargs is None:
        trace_shift_kwargs = {}

    if not isinstance(mb, MultiBeam):
        mb = MultiBeam(beams=mb, **multibeam_kwargs)

    if fit_trace_shift:
        mb.fit_trace_shift(**trace_shift_kwargs)

    new_beam_list = []

    for filt, pa_info in tqdm(
        mb.PA.items(), desc="Stacking beams", disable=tqdm_disabled()
    ):
        for pa, pa_beam_idxs in pa_info.items():

            pa_beam_idxs = np.array(pa_beam_idxs)

            if split_by_fwcpos:
                # Round to avoid numerical noise
                fwcpos_arr = np.round(
                    np.asarray(
                        [
                            getattr(mb.beams[b].beam, "fwcpos", 0) or 0
                            for b in pa_beam_idxs
                        ]
                    ),
                    3,
                )
                grouped_beam_idxs = []

                unique, u_inv = np.unique(fwcpos_arr, return_inverse=True)

                for i, u in enumerate(unique):
                    sub_idxs = pa_beam_idxs[u_inv == i]
                    if cluster_beams:
                        grouped_beam_idxs.extend(
                            cluster_beams_centres(mb, sub_idxs, dbscan_kwargs)
                        )
                    else:
                        grouped_beam_idxs.append(sub_idxs)
            elif cluster_beams:
                grouped_beam_idxs = cluster_beams_centres(
                    mb, pa_beam_idxs, dbscan_kwargs
                )
            else:
                grouped_beam_idxs = [pa_beam_idxs]

            for beam_idxs in grouped_beam_idxs:

                ref_beam_0 = mb.beams[beam_idxs[0]]

                # As a reference beam, we use the one with the smallest shift from the centre
                # along the x-axis
                # This minimises the chance of trace pixel errors due to integer rounding
                # in the grizli and grismconf code
                direct_cen = (
                    np.asarray(ref_beam_0.direct.data["REF"].shape[::-1])  # + 1
                ) / 2

                shift_dx = np.zeros((len(beam_idxs), 2))
                for i, b_i in enumerate(beam_idxs):
                    pix = (
                        mb.beams[b_i]
                        .direct.wcs.all_world2pix(
                            [[mb.ra, mb.dec]], 1, ra_dec_order=True
                        )
                        .flatten()
                    )
                    shift_dx[i] = direct_cen - pix

                best_idx = beam_idxs[
                    np.argmin(np.abs(shift_dx[:, 0] - np.round(shift_dx[:, 0])))
                ]
                new_beam = deepcopy(mb.beams[best_idx])

                # Set centre of direct image to the actual coordinates
                shift_crpix = direct_cen - np.array(
                    new_beam.direct.wcs.all_world2pix(
                        [[mb.ra, mb.dec]],
                        1,
                        ra_dec_order=True,
                    ).flatten()
                )

                new_beam.grism.wcs = grizli_utils.transform_wcs(
                    new_beam.grism.wcs,
                    translation=[
                        shift_crpix[0] - new_beam.beam.xoffset,
                        shift_crpix[1] - new_beam.beam.yoffset,
                    ],
                )
                new_beam.direct.wcs = grizli_utils.transform_wcs(
                    new_beam.direct.wcs, translation=shift_crpix
                )

                # Initialise output arrays (and get shapes)
                sh = new_beam.sh
                outsci_sum = np.zeros(sh, dtype=np.float32)
                outwht = np.zeros(sh, dtype=np.float32)

                outcon_sum = np.zeros(sh, dtype=np.float32)
                outwc = np.zeros(sh, dtype=np.float32)

                dir_sh = new_beam.direct.data["REF"].shape
                outdir_sum = np.zeros(dir_sh, dtype=np.float32)
                outwd = np.zeros(dir_sh, dtype=np.float32)

                dir_scale = np.nanmedian(
                    new_beam.direct.data["REF"] / new_beam.beam.direct
                )

                new_seg = grizli_utils.blot_nearest_exact(
                    ref_beam_0.beam.seg,
                    ref_beam_0.direct.wcs,
                    new_beam.direct.wcs,
                    verbose=False,
                    stepsize=-1,
                    scale_by_pixel_area=False,
                )

                for idx in beam_idxs:

                    beam = mb.beams[idx]
                    direct_wcs_i = beam.direct.wcs.copy()

                    in_pix_d = direct_wcs_i.all_world2pix(
                        [[mb.ra, mb.dec]], 1, ra_dec_order=True
                    ).flatten()
                    dx_d = float(direct_cen[0] - in_pix_d[0])
                    dy_d = float(direct_cen[1] - in_pix_d[1])

                    grism_wht = beam.ivar.copy().astype(np.float32)
                    grism_wht[~np.isfinite(grism_wht)] = 0.0

                    direct_wht = np.ones_like(beam.direct.data["REF"], dtype=np.float32)
                    direct_wht[~np.isfinite(beam.direct.data["REF"])] = 0.0

                    # Direct image
                    shift_and_accumulate_2d(
                        beam.direct.data["REF"].astype(np.float32),
                        direct_wht,
                        dx_d,
                        dy_d,
                        outdir_sum,
                        outwd,
                    )

                    # Dispersed science spectrum
                    shift_and_accumulate_2d(
                        beam.grism.data["SCI"].astype(np.float32),
                        grism_wht,
                        dx_d,
                        dy_d,
                        outsci_sum,
                        outwht,
                    )

                    # Dispersed contamination model
                    shift_and_accumulate_2d(
                        beam.contam.astype(np.float32),
                        grism_wht,
                        dx_d,
                        dy_d,
                        outcon_sum,
                        outwc,
                    )

                # Correct for weighting
                outsci = np.zeros(sh, dtype=np.float32)
                mask_sci = outwht > 0.0
                outsci[mask_sci] = outsci_sum[mask_sci] / outwht[mask_sci]

                outdir = np.zeros(dir_sh, dtype=np.float32)
                mask_dir = outwd > 0.0
                outdir[mask_dir] = outdir_sum[mask_dir] / outwd[mask_dir]

                outcon = np.zeros(sh, dtype=np.float32)
                mask_con = outwc > 0.0
                outcon[mask_con] = outcon_sum[mask_con] / outwc[mask_con]

                # Variance from accumulated inverse-variance weights
                outvar = np.zeros(sh, dtype=np.float32)
                outvar[mask_sci] = 1.0 / outwht[mask_sci]

                new_beam.grism.data["SCI"] = outsci
                new_beam.grism.data["ERR"] = np.sqrt(outvar)
                new_beam.grism.data["DQ"] = np.zeros_like(outsci, dtype=np.int32)
                new_beam.contam = outcon
                new_beam.direct.data["REF"] = outdir
                new_beam.direct.header.update(
                    grizli_utils.to_header(new_beam.direct.wcs)
                )
                new_beam.grism.header.update(grizli_utils.to_header(new_beam.grism.wcs))

                origin_med = np.round(
                    np.nanmedian([mb.beams[i].direct.origin for i in beam_idxs], axis=0)
                ).astype(int)
                pad_med = int(
                    np.round(np.nanmedian([mb.beams[i].direct.pad for i in beam_idxs]))
                )
                grow_med = int(
                    np.round(np.nanmedian([mb.beams[i].direct.grow for i in beam_idxs]))
                )

                new_beam.beam = GrismDisperser(
                    id=mb.id,
                    direct=outdir,
                    segmentation=new_seg,
                    origin=origin_med,
                    pad=pad_med,
                    grow=grow_med,
                    beam=ref_beam_0.beam.beam,
                    xcenter=0,
                    ycenter=0,
                    conf=ref_beam_0.beam.conf,
                    fwcpos=ref_beam_0.beam.fwcpos,
                    MW_EBV=ref_beam_0.beam.MW_EBV,
                    xoffset=0.0,
                    yoffset=0.0,
                )
                new_beam.beam.compute_model()

                new_beam.modelf = new_beam.beam.modelf
                new_beam.model = new_beam.beam.modelf.reshape(new_beam.beam.sh_beam)

                is_jwst = getattr(ref_beam_0, "isJWST", True)
                new_beam._parse_from_data(
                    isJWST=is_jwst,
                    contam_sn_mask=[10, 3],
                    min_mask=mb.min_mask,
                    min_sens=mb.min_sens,
                    mask_resid=mb.mask_resid,
                )

                if np.isfinite(dir_scale) and dir_scale != 0:
                    new_beam.direct.data["REF"] /= dir_scale
                new_beam.direct.ref_photflam = new_beam.direct.photflam

                new_beam_list.append(new_beam)

    return MultiBeam(
        new_beam_list,
        group_name=mb.group_name,
        fcontam=mb.fcontam,
        min_mask=mb.min_mask,
        min_sens=mb.min_sens,
        mask_resid=mb.mask_resid,
    )


def gen_psf(
    multibeam: MultiBeam,
    bounding_cutout_kwargs: dict | None = None,
    reproject_method: str = "exact",
    subpixel_sampling: int = 5,
    n_cores: int = 1,
    **stpsf_kwargs,
) -> dict:
    """
    Generate a PSF aligned with the direct image in extracted beams.

    Wraps :func:`wfss_tools.imaging.psf.gen_stpsf` for backward
    compatibility with `grizli.multifit.MultiBeam` objects, matching the
    rotation of the direct imaging via ``"PA_APER"`` and reprojecting onto
    the direct image WCS of each unique grism and filter combination.

    Parameters
    ----------
    multibeam : MultiBeam
        The grizli-extracted multiple beams object.
    bounding_cutout_kwargs : dict, optional
        Keyword arguments passed to `get_bounding_cutout_slice`.
    reproject_method : str, optional
        The function used for reprojecting the PSF onto the beam WCS.
        Must be ``"exact"`` (`reproject.reproject_exact`) or ``"subpixel"``
        (`wfss_tools.imaging.reproject.reproject_subpixel`). Default is
        ``"exact"``.
    subpixel_sampling : int, optional
        Subpixel sampling factor used when ``reproject_method="subpixel"``.
        Default is ``5``.
    n_cores : int, optional
        Number of worker cores forwarded to
        :func:`wfss_tools.imaging.psf.gen_stpsf`. ``1`` runs serially,
        values ``> 1`` enable parallel exact reprojection, and negative
        values resolve via `~wfss_tools.config.resolve_n_cores`. By default
        ``1``.
    **stpsf_kwargs : dict
        Additional keyword arguments forwarded to
        :func:`wfss_tools.imaging.psf.gen_stpsf`.

    Returns
    -------
    dict
        A dictionary keyed by each unique grism and filter combination, with
        values containing the reprojected ``float32`` PSF arrays.
    """
    psf_aligned_images = {}

    for beam_cutout in multibeam.beams:
        beam_name = f"{beam_cutout.grism.pupil}-{beam_cutout.grism.filter}"
        if beam_name not in psf_aligned_images:
            header = beam_cutout.direct.header
            call_kwargs = {
                "ra": multibeam.ra,
                "dec": multibeam.dec,
                "metadata": header,
                **stpsf_kwargs,
            }
            pupil = header.get("PUPIL")
            if pupil is not None and not str(pupil).upper().startswith("CLEAR"):
                call_kwargs.setdefault("filter_name", pupil)

            psf_aligned_images[beam_name] = gen_stpsf(
                ref_wcs=beam_cutout.direct.wcs,
                ref_shape=beam_cutout.direct.sh,
                bounding_cutout_kwargs=bounding_cutout_kwargs,
                reproject_method=reproject_method,
                subpixel_sampling=subpixel_sampling,
                n_cores=n_cores,
                **call_kwargs,
            )

    return psf_aligned_images
