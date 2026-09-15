"""Backward-compatible facade.

Prefer `import Dispersive_XAS as dxas` for new code.
"""

from .core.analysis import XAS_spec, spec_average
from .batch import AnalysisConfig, BatchAnalysisConfig, run_analysis, run_large_quantity_analysis
from .core.batch import (
    apply_calibration_to_scan,
    calibrate_from_reference_foil,
    find_h5_files,
    find_nearest_flatfield,
    load_calibration_model,
    norm_spec_preview,
    save_calibration_model,
)
from .core.calibration import EDXAS_Calibrate, calibrate_regression
from .core.data_io import (
    load_bluesky_h5,
    load_mask_h5,
    load_nexus_entry,
    load_processed,
    load_processed_scans,
    raw_loading,
    save_mask_h5,
    saveh5,
)
from .core.image_processing import find_shifts, register_thresholding, stitch_scans
from .core.preprocessing import pre_process, pre_process_scan, ximea_correction
from .core.roi import (
    build_roi_mask,
    fit_tilted_band_roi,
    infer_tilted_band_roi_from_paths,
    load_roi_json,
    make_tilted_band_roi,
    normalize_roi_spec,
    prepare_roi_weights,
    roi_boundary_rows,
    roi_row_bounds,
    roi_weighted_column_mean,
    save_roi_json,
    tilted_band_controls_from_roi,
)
from .core.spectrum import (
    atten_slope_corr,
    find_edge_jump,
    find_edge_pnts,
    intensity_at_energy,
    interpt_spec,
    norm_spec,
    peak_finder,
    spec_cropping,
    spec_save,
    spec_shaper,
    spec_wrapper,
    spectrum_generate,
)
from .core.standards import list_standards, standard_spec
from .core.utils import (
    binning,
    change_font_size,
    color_gradient,
    date_today,
    make_gif,
    make_video,
    time_now,
    timestamp_convert,
)
from .visualization import PgSpec, show_roi
from .web import (
    TiltedBandROIEditor,
    plot_spectra_in_chunks,
    preview_spectra_html,
    write_mapping_index,
    write_mapping_report,
    select_rect_roi,
    select_tilted_band_roi,
    show_image,
    show_image_stack,
    show_line,
    show_lines,
    show_mask_overlay,
)
