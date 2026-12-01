"""Join measured analog frame resources with future measured digital keyframes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DigitalMeasurement:
    occupied_bandwidth_hz: float
    full_frame_duration_s: float
    keyframe_period_frames: int = 17


def hybrid_resource_per_gop(analog_bandwidth_hz, analog_full_duration_s,
                            digital: DigitalMeasurement, channel_bandwidth_hz):
    """Returns measured bandwidth-time accounting for a 17-frame GOP.

    Only call with a measured digital OBW and duration. The two transmissions
    are assumed scheduled serially; this routine does not infer reliability
    or claim spectral efficiency improvement.
    """
    if min(analog_bandwidth_hz,analog_full_duration_s,
           digital.occupied_bandwidth_hz,digital.full_frame_duration_s,
           channel_bandwidth_hz)<=0:
        raise ValueError("all measured inputs must be positive")
    n=digital.keyframe_period_frames
    if n!=17:raise ValueError("GOP must remain 17")
    analog_bwt=(n-1)*analog_bandwidth_hz*analog_full_duration_s
    digital_bwt=digital.occupied_bandwidth_hz*digital.full_frame_duration_s
    total_s=(n-1)*analog_full_duration_s+digital.full_frame_duration_s
    return dict(analog_bwt_hz_s=analog_bwt,digital_bwt_hz_s=digital_bwt,
                total_bwt_hz_s=analog_bwt+digital_bwt,
                average_occupied_bandwidth_hz=(analog_bwt+digital_bwt)/total_s,
                wideband_channel_occupancy_fraction=(analog_bwt+digital_bwt)/
                                                    (channel_bandwidth_hz*total_s))
