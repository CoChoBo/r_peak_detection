"""R-peak detector registry."""

from .elgendi import (
    detect_rpeaks as detect_elgendi,
    detect_rpeaks_mad_local as detect_elgendi_mad_local,
    detect_rpeaks_offset_local as detect_elgendi_offset_local,
)
from .kf_proposed import detect_rpeaks as detect_kf_proposed
from .kf_proposed import detect_rpeaks_global_mad as detect_kf_proposed_global_mad
from .multievent_uncertainty import detect_rpeaks as detect_multievent_uncertainty
from .pan_tompkins import (
    detect_rpeaks as detect_pan_tompkins,
    detect_rpeaks_original as detect_pan_tompkins_original,
    detect_rpeaks_pt as detect_pan_tompkins_pt,
    detect_rpeaks_ptpp as detect_pan_tompkins_ptpp,
)


DETECTORS = {
    "pan_tompkins": detect_pan_tompkins,
    "pan_tompkins_original": detect_pan_tompkins_original,
    "pan_tompkins_pt": detect_pan_tompkins_pt,
    "pan_tompkins_ptpp": detect_pan_tompkins_ptpp,
    "elgendi": detect_elgendi,
    "elgendi_offset_local": detect_elgendi_offset_local,
    "elgendi_mad_local": detect_elgendi_mad_local,
    "kf_proposed": detect_kf_proposed,
    "kf_proposed_global_mad": detect_kf_proposed_global_mad,
    "multievent_uncertainty": detect_multievent_uncertainty,
}
